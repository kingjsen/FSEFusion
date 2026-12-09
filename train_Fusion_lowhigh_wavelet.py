# -*- coding: utf-8 -*-

import sys
import os
sys.path.append(os.getcwd())
import argparse
import time
import datetime
import random
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import logging
logging.basicConfig(level=logging.CRITICAL)

import kornia
import kornia.geometry.transform

from nets.Unet5 import UNet5
from nets.SDUfuser import SDUfuser
from utils import loss_fusion, H5Dataset

kornia.rotate = kornia.geometry.transform.rotate


def parse_args():
    parser = argparse.ArgumentParser(description="Train SDUfuser with wavelet low-frequency equivariance and high-frequency source guidance.")
    parser.add_argument("--num-epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda-low", type=float, default=0.05)
    parser.add_argument("--lambda-high", type=float, default=0.2)
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--save-interval", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--shift-num", type=int, default=3)
    parser.add_argument("--rotate-num", type=int, default=3)
    parser.add_argument("--flip-num", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-tag", default="lowhigh_wavelet")
    return parser.parse_args()


args = parse_args()
num_epochs = args.num_epochs
lr = args.lr
lambda_low = args.lambda_low
lambda_high = args.lambda_high
global_batch_size = args.global_batch_size
save_interval = args.save_interval
num_workers = args.num_workers
shift_num = args.shift_num
rotate_num = args.rotate_num
flip_num = args.flip_num
seed = args.seed

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False


def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1

    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
        rank = dist.get_rank()
    else:
        local_rank = 0
        rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return distributed, rank, local_rank, world_size, device


def is_main_process(rank):
    return rank == 0


def flip_transforms(x, n_trans):
    assert n_trans <= 3, 'n_flip should less than 3'
    parts = []
    if n_trans >= 1:
        parts.append(kornia.geometry.transform.hflip(x))
    if n_trans >= 2:
        vflip = kornia.geometry.transform.vflip(x)
        parts.append(vflip)
    if n_trans == 3:
        parts.append(kornia.geometry.transform.hflip(vflip))
    return torch.cat(parts, dim=0)


def apply_same_transform(xs, shift_n, rotate_n, flip_n):
    assert len(xs) > 0, 'apply_same_transform needs at least one tensor.'
    h, w = xs[0].shape[-2], xs[0].shape[-1]

    if shift_n > 0:
        assert shift_n <= h - 1 and shift_n <= w - 1, 'n_shifts should less than {}'.format(h - 1)
        shifts_row = random.sample(list(np.concatenate([-1 * np.arange(1, h), np.arange(1, h)])), shift_n)
        shifts_col = random.sample(list(np.concatenate([-1 * np.arange(1, w), np.arange(1, w)])), shift_n)
    if rotate_n > 0:
        theta_list = np.arange(10, 360, int(360 / rotate_n))

    outputs = []
    for x in xs:
        parts = [x]
        if shift_n > 0:
            x_shift = torch.cat(
                [torch.roll(x, shifts=[sx, sy], dims=[-2, -1]).type_as(x) for sx, sy in zip(shifts_row, shifts_col)],
                dim=0,
            )
            parts.append(x_shift)
        if rotate_n > 0:
            x_rotate = torch.cat(
                [kornia.rotate(x, torch.tensor([theta], device=x.device, dtype=x.dtype)) for theta in theta_list],
                dim=0,
            )
            parts.append(x_rotate)
        if flip_n > 0:
            parts.append(flip_transforms(x, flip_n))
        outputs.append(torch.cat(parts, dim=0))

    return tuple(outputs)


class HaarDWT(torch.nn.Module):
    def __init__(self):
        super(HaarDWT, self).__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer("filters", filters)

    def forward(self, x):
        b, c, h, w = x.shape
        filters = self.filters.to(dtype=x.dtype).repeat(c, 1, 1, 1)
        y = torch.nn.functional.conv2d(x, filters, stride=2, padding=0, groups=c)
        y = y.view(b, c, 4, h // 2, w // 2)
        low = y[:, :, 0]
        high = y[:, :, 1:]
        return low, high


def normalize_per_image(x):
    b = x.shape[0]
    flat = x.reshape(b, -1)
    stat_shape = [b] + [1] * (x.ndim - 1)
    x_min = flat.min(dim=1)[0].reshape(stat_shape)
    x_max = flat.max(dim=1)[0].reshape(stat_shape)
    return (x - x_min) / torch.clamp(x_max - x_min, min=1e-8)


distributed, rank, local_rank, world_size, device = setup_distributed()

if global_batch_size % world_size != 0:
    raise ValueError("global_batch_size must be divisible by the number of DDP processes.")
batch_size = global_batch_size // world_size

process_seed = seed + rank
random.seed(process_seed)
np.random.seed(process_seed)
torch.manual_seed(process_seed)
torch.cuda.manual_seed_all(process_seed)

if is_main_process(rank):
    if distributed:
        print(
            "Using DDP: world_size=%d, per_gpu_batch_size=%d, global_batch_size=%d"
            % (world_size, batch_size, global_batch_size)
        )
    else:
        print("Using single process: batch_size=%d" % batch_size)
    print(
        "Config: lr=%g, lambda_low=%g, lambda_high=%g, transform=(shift:%d, rotate:%d, flip:%d), wavelet=haar_directional"
        % (lr, lambda_low, lambda_high, shift_num, rotate_num, flip_num)
    )

model = SDUfuser().to(device)

F2V_path = os.path.join("model", "Av.pth")
F2I_path = os.path.join("model", "Ai.pth")

F2Vmodel = UNet5().to(device)
F2Vmodel.load_state_dict(torch.load(F2V_path, map_location=device))
F2Vmodel.eval()

F2Imodel = UNet5().to(device)
F2Imodel.load_state_dict(torch.load(F2I_path, map_location=device))
F2Imodel.eval()

for p in F2Vmodel.parameters():
    p.requires_grad_(False)
for p in F2Imodel.parameters():
    p.requires_grad_(False)

if distributed:
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
model.train()

generator = torch.Generator()
generator.manual_seed(seed)
dataset = H5Dataset(os.path.join("Data", "MSRS_train_128_200.h5"))
sampler = DistributedSampler(
    dataset,
    num_replicas=world_size,
    rank=rank,
    shuffle=True,
    seed=seed,
) if distributed else None

trainloader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=(sampler is None),
    sampler=sampler,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=(num_workers > 0),
    generator=None if distributed else generator,
)
timestamp = "%s_%s" % (
    args.save_tag,
    datetime.datetime.now().strftime("%m-%d-%H-%M"),
)
save_dir = os.path.join("model", timestamp)

loss = loss_fusion()
dwt = HaarDWT().to(device)

prev_time = time.time()


def wavelet_source_loss(fused_t, ir_t, vis_t):
    _, fused_high = dwt(fused_t)
    _, ir_high = dwt(ir_t)
    _, vis_high = dwt(vis_t)

    fused_high = torch.abs(fused_high)
    ir_high = torch.abs(ir_high)
    vis_high = torch.abs(vis_high)
    src_high = torch.max(ir_high, vis_high).detach()
    high_weight = normalize_per_image(src_high).detach()
    loss_map = high_weight * torch.abs(fused_high - src_high)
    return loss_map.sum() / torch.clamp(high_weight.sum(), min=1e-8)


def save_checkpoint(epoch):
    if is_main_process(rank):
        save_model = model.module if isinstance(model, DDP) else model
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "epoch%d.pth" % epoch)
        torch.save(save_model.state_dict(), save_path)
        print("Saved checkpoint:", save_path)
    if distributed:
        dist.barrier()


for epoch in range(num_epochs):
    if sampler is not None:
        sampler.set_epoch(epoch)

    for i, (data_IR, data_VIS, index) in enumerate(trainloader):
        data_VIS = data_VIS.to(device, non_blocking=True)
        data_IR = data_IR.to(device, non_blocking=True)

        fused = model(data_IR, data_VIS)
        fused_ref_t, data_IR_t, data_VIS_t = apply_same_transform(
            (fused, data_IR, data_VIS),
            shift_num,
            rotate_num,
            flip_num,
        )
        fused_ref_t = fused_ref_t.detach()
        fused_t = model(data_IR_t, data_VIS_t)

        optimizer.zero_grad()
        loss_sensing = loss(F2Vmodel(fused), data_VIS) + loss(F2Imodel(fused), data_IR)
        fused_low, _ = dwt(fused_t)
        ref_low, _ = dwt(fused_ref_t)
        loss_low_eq = torch.mean(torch.abs(fused_low - ref_low))
        loss_high_src = wavelet_source_loss(fused_t, data_IR_t, data_VIS_t)
        loss_total = loss_sensing + lambda_low * loss_low_eq + lambda_high * loss_high_src
        loss_total.backward()
        optimizer.step()

        batches_done = epoch * len(trainloader) + i
        batches_left = num_epochs * len(trainloader) - batches_done
        time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
        prev_time = time.time()
        if is_main_process(rank):
            print(
                "[Epoch %d/%d] [Batch %d/%d] [loss_total: %f] [sense: %f] [low: %f] [high: %f] ETA: %.10s"
                % (
                    epoch + 1,
                    num_epochs,
                    i,
                    len(trainloader),
                    loss_total.item(),
                    loss_sensing.item(),
                    loss_low_eq.item(),
                    loss_high_src.item(),
                    time_left,
                )
            )

    scheduler.step()
    if (epoch + 1) % save_interval == 0:
        save_checkpoint(epoch + 1)

if num_epochs % save_interval != 0:
    save_checkpoint(num_epochs)

if distributed:
    dist.destroy_process_group()


# Single GPU:
# python train_Fusion_lowhigh_wavelet.py
#
# Multiple GPUs:
# CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_Fusion_lowhigh_wavelet.py

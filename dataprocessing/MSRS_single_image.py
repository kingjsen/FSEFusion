import argparse
from pathlib import Path

import numpy as np
from skimage.io import imread, imsave


def parse_args():
    parser = argparse.ArgumentParser(
        description="Apply the MSRS training preprocessing to one image."
    )
    parser.add_argument("--input", required=True, help="Path to an IR or visible image.")
    parser.add_argument("--output", required=True, help="Directory for accepted patches.")
    parser.add_argument(
        "--modality",
        required=True,
        choices=("ir", "vis"),
        help="Use 'ir' for a grayscale infrared image or 'vis' for an RGB visible image.",
    )
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=200)
    parser.add_argument("--contrast-threshold", type=float, default=0.1)
    return parser.parse_args()


def prepare_image(path, modality):
    image = imread(path)

    if modality == "vis":
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError("Visible input must be an RGB image.")
        image = image[..., :3].astype(np.float32) / 255.0
        image = (
            image[..., 0] * 0.299
            + image[..., 1] * 0.587
            + image[..., 2] * 0.114
        )
    else:
        if image.ndim != 2:
            raise ValueError("Infrared input must be a single-channel image.")
        image = image.astype(np.float32) / 255.0

    return image


def is_low_contrast(image, fraction_threshold, lower_percentile=10, upper_percentile=90):
    lower, upper = np.percentile(image, [lower_percentile, upper_percentile])
    if upper <= 1e-8:
        return True
    return (upper - lower) / upper < fraction_threshold


def extract_patches(image, patch_size, stride):
    height, width = image.shape
    for top in range(0, height - patch_size + 1, stride):
        for left in range(0, width - patch_size + 1, stride):
            patch = image[top : top + patch_size, left : left + patch_size]
            yield top, left, patch


def main():
    args = parse_args()
    if args.patch_size <= 0 or args.stride <= 0:
        raise ValueError("patch-size and stride must be positive.")

    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError("Input image does not exist: {}".format(input_path))

    image = prepare_image(input_path, args.modality)
    if min(image.shape) < args.patch_size:
        raise ValueError(
            "Image size {} is smaller than patch size {}.".format(
                image.shape, args.patch_size
            )
        )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    accepted = 0
    rejected = 0
    for top, left, patch in extract_patches(image, args.patch_size, args.stride):
        if is_low_contrast(patch, args.contrast_threshold):
            rejected += 1
            continue

        filename = "{}_{:04d}_y{}_x{}.png".format(
            input_path.stem, accepted, top, left
        )
        patch_uint8 = np.clip(patch * 255.0, 0, 255).astype(np.uint8)
        imsave(str(output_dir / filename), patch_uint8)
        accepted += 1

    print("Input: {}".format(input_path))
    print("Image size: {}x{}".format(image.shape[1], image.shape[0]))
    print("Accepted patches: {}".format(accepted))
    print("Rejected low-contrast patches: {}".format(rejected))
    print("Output directory: {}".format(output_dir.resolve()))


if __name__ == "__main__":
    main()

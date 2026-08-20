"""Create four high-pass Depth Anything V2 prior directories for SiDF-SR."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import tifffile
from tqdm import tqdm


DIRECTIONS = ("0", "90", "180", "270")


def highpass_filter(image, kernel_size, sigma):
    """Subtract a Gaussian low-pass image and min-max normalize each raster."""
    image = image.astype(np.float32, copy=False)
    lowpass = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    highpass = image - lowpass
    value_min = float(np.nanmin(highpass))
    value_max = float(np.nanmax(highpass))
    if value_max <= value_min:
        return np.zeros_like(highpass, dtype=np.float32)
    return ((highpass - value_min) / (value_max - value_min)).astype(np.float32)


def process_direction(data_root, direction, kernel_size, sigma, overwrite):
    source = data_root / f"Depth_Sen_Q1_1_{direction}"
    destination = data_root / f"Depth_Sen_Q1_1_{direction}_highpass"
    if not source.is_dir():
        raise FileNotFoundError(f"Missing source directory: {source}")
    destination.mkdir(parents=True, exist_ok=True)

    files = sorted(source.glob("*.tif"))
    if not files:
        raise FileNotFoundError(f"No TIFF files found in: {source}")

    written = 0
    skipped = 0
    for source_path in tqdm(files, desc=f"High-pass {direction} degrees"):
        destination_path = destination / source_path.name
        if destination_path.exists() and not overwrite:
            skipped += 1
            continue
        prior = tifffile.imread(source_path)
        tifffile.imwrite(destination_path, highpass_filter(prior, kernel_size, sigma))
        written += 1
    return written, skipped


def main():
    parser = argparse.ArgumentParser(
        description="Create the four high-pass depth-prior directories used by SiDF-SR."
    )
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--kernel_size", type=int, default=15)
    parser.add_argument("--sigma", type=float, default=3.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.kernel_size <= 0 or args.kernel_size % 2 == 0:
        raise ValueError("--kernel_size must be a positive odd integer")
    if args.sigma <= 0:
        raise ValueError("--sigma must be positive")
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"Missing data root: {args.data_root}")

    for direction in DIRECTIONS:
        written, skipped = process_direction(
            args.data_root, direction, args.kernel_size, args.sigma, args.overwrite
        )
        print(f"{direction} degrees: wrote {written}, skipped {skipped}")


if __name__ == "__main__":
    main()

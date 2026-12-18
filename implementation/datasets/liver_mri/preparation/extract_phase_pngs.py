"""Render one selected liver MRI phase as 36 grayscale PNGs."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

N_SLICES = 36


def volume_to_pngs(nii_path: Path, out_dir: Path, n_slices: int = N_SLICES):
    img = nib.load(str(nii_path))
    img = nib.as_closest_canonical(img)
    data = img.get_fdata()
    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"unexpected ndim={data.ndim} in {nii_path}")

    # z is the last axis after canonical reorientation
    Z = data.shape[2]
    if Z <= 0:
        raise ValueError(f"empty Z in {nii_path}")

    idxs = np.linspace(0, Z - 1, n_slices).round().astype(int)

    # Per-volume percentile normalization
    lo = float(np.percentile(data, 1.0))
    hi = float(np.percentile(data, 99.5))
    if hi <= lo:
        lo, hi = float(data.min()), float(max(data.max(), data.min() + 1e-6))

    out_dir.mkdir(parents=True, exist_ok=True)
    for i, z in enumerate(idxs):
        sl = data[:, :, int(z)]
        sl = np.rot90(sl, k=1)
        arr = np.clip((sl - lo) / (hi - lo), 0.0, 1.0) * 255.0
        Image.fromarray(arr.astype(np.uint8)).save(str(out_dir / f"{i:02d}.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    volume_to_pngs(args.volume, args.output_dir)

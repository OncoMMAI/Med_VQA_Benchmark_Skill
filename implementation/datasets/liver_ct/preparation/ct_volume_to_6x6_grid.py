#!/usr/bin/env python3
"""
Generate one 6x6 grid image per CT phase for exams listed in a CSV.

Rules implemented:
- Exam key: (Encrypted Patient MRN, Encrypted Accession Number)
- Exam path: <data_root>/<mrn>/ct_<accn>/<phase>/*.nii.gz
- Run TotalSegmentator liver segmentation per selected CT series
- Use only z slices that contain liver mask voxels
- If a phase has multiple series, pick the best series by:
  1) largest number of slices
  2) largest in-plane area
  3) smallest z spacing
- Crop outer x/y padding where voxels are exactly boundary (-1000 by default)
- Window for display using HU range [-100, 200]
- Build one 6x6 (36-slice) grid image per phase
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image


CODE_ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = Path(os.getenv("VQA_DATASETS_DIR", CODE_ROOT / "datasets")) / "liver_ct"
DEFAULT_CSV = DATASET_ROOT / "manifests" / "cases.csv"
DEFAULT_DATA_ROOT = os.getenv("LIVER_CT_ROOT", str(DATASET_ROOT / "source"))
DEFAULT_OUTPUT_DIR = DATASET_ROOT / "images" / "rendered"
PROJECT_ROOT = CODE_ROOT
DEFAULT_CACHE_ROOT = Path(os.getenv("VQA_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")) / "cache" / "datasets" / "liver_ct"
DEFAULT_PREP_ROOT = Path(os.getenv("VQA_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")) / "dataset_preparation" / "liver_ct"

MRN_COL = "Encrypted Patient MRN"
ACCN_COL = "Encrypted Accession Number"


@dataclass
class PhaseResult:
    mrn: str
    accn: str
    phase: str
    status: str
    series_path: str
    output_png: str
    original_shape: str
    cropped_shape: str
    crop_bbox_xy: str
    liver_slice_count: int
    liver_slice_range: str
    selected_slice_indices: str
    error: str = ""


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()) or "unknown"


def load_exam_list(csv_path: Path) -> List[Tuple[str, str]]:
    df = pd.read_csv(csv_path, usecols=[MRN_COL, ACCN_COL])
    df[MRN_COL] = df[MRN_COL].astype(str).str.strip()
    df[ACCN_COL] = df[ACCN_COL].astype(str).str.strip()
    df = df[(df[MRN_COL] != "") & (df[ACCN_COL] != "")]
    pairs = (
        df[[MRN_COL, ACCN_COL]]
        .drop_duplicates()
        .reset_index(drop=True)
        .itertuples(index=False, name=None)
    )
    return list(pairs)


def list_nifti_files(phase_dir: Path) -> List[Path]:
    paths = sorted(phase_dir.glob("*.nii.gz"))
    paths.extend(sorted(phase_dir.glob("*.nii")))
    return paths


def series_score(path: Path) -> Optional[Tuple[int, int, float]]:
    try:
        img = nib.load(str(path))
        shape = img.shape
        if len(shape) != 3:
            return None
        zooms = img.header.get_zooms()
        z_spacing = float(abs(zooms[2])) if len(zooms) >= 3 else float("inf")
        z_slices = int(shape[2])
        inplane_area = int(shape[0]) * int(shape[1])
        # Maximize slices and area, minimize z spacing.
        return (z_slices, inplane_area, -z_spacing)
    except Exception:
        return None


def validate_3d_series(path: Path, min_z_slices: int) -> Tuple[bool, str]:
    try:
        shape = tuple(int(x) for x in nib.load(str(path)).shape)
    except Exception as e:
        return False, f"{path.name}: unreadable NIfTI ({e})"
    if len(shape) != 3:
        return False, f"{path.name}: non-3D shape {shape}"
    if int(shape[2]) < int(min_z_slices):
        return False, f"{path.name}: too few z slices {shape[2]} < {min_z_slices}"
    return True, ""


def pick_best_series(nifti_paths: Sequence[Path]) -> Optional[Path]:
    best: Optional[Path] = None
    best_score: Optional[Tuple[int, int, float]] = None
    for path in nifti_paths:
        score = series_score(path)
        if score is None:
            continue
        if best_score is None or score > best_score:
            best_score = score
            best = path
    return best


def load_volume(path: Path) -> np.ndarray:
    img = nib.load(str(path))
    img = nib.as_closest_canonical(img)
    vol = img.get_fdata(dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {vol.shape}")
    return vol


def run_liver_segmentation(
    series_path: Path,
    cache_mask_path: Path,
    totalseg_home_dir: Path,
    totalseg_weights_path: Path,
    device: str = "gpu",
    fast: bool = False,
    force_resegment: bool = False,
) -> np.ndarray:
    os.environ["TOTALSEG_HOME_DIR"] = str(totalseg_home_dir)
    os.environ["TOTALSEG_WEIGHTS_PATH"] = str(totalseg_weights_path)
    totalseg_home_dir.mkdir(parents=True, exist_ok=True)
    totalseg_weights_path.mkdir(parents=True, exist_ok=True)

    if cache_mask_path.exists() and not force_resegment:
        mask_img = nib.load(str(cache_mask_path))
        mask_img = nib.as_closest_canonical(mask_img)
        mask = mask_img.get_fdata(dtype=np.float32)
        if mask.ndim > 3:
            mask = mask[..., 0]
        if mask.ndim != 3:
            raise ValueError(
                f"Cached liver mask is not 3D: {mask.shape} ({cache_mask_path})"
            )
        return mask > 0

    try:
        from totalsegmentator.python_api import totalsegmentator
    except Exception as e:
        raise RuntimeError(
            "Failed to import TotalSegmentator. Please use an env with "
            "`totalsegmentator` installed (e.g. nnunet2)."
        ) from e

    # Keep consistent with existing pipeline:
    # 1) flip input LR before inference
    # 2) run TotalSegmentator on flipped volume
    # 3) flip predicted liver mask LR back
    src_img = nib.load(str(series_path))
    src_img = nib.as_closest_canonical(src_img)
    src_data = src_img.get_fdata(dtype=np.float32)
    if src_data.ndim != 3:
        raise ValueError(
            f"TotalSegmentator expects 3D input, got shape {src_data.shape} "
            f"for {series_path}"
        )
    flipped_data = src_data[::-1, :, :]
    flipped_img = nib.Nifti1Image(flipped_data, affine=src_img.affine)

    flipped_input_path = cache_mask_path.parent / "_input_flipped_for_totalseg.nii.gz"
    cache_mask_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(flipped_img, str(flipped_input_path))

    try:
        mask_img = totalsegmentator(
            input=str(flipped_input_path),
            output=None,
            task="total",
            roi_subset=["liver"],
            skip_saving=True,
            quiet=True,
            fast=fast,
            device=device,
        )
    except Exception as e:
        raise RuntimeError(f"TotalSegmentator failed for {series_path}: {e}") from e

    mask_data_flipped = mask_img.get_fdata(dtype=np.float32)
    if mask_data_flipped.ndim > 3:
        mask_data_flipped = mask_data_flipped[..., 0]
    if mask_data_flipped.ndim != 3:
        raise ValueError(
            f"TotalSegmentator returned non-3D mask {mask_data_flipped.shape} "
            f"for {series_path}"
        )
    mask_data = mask_data_flipped[::-1, :, :]
    mask_img = nib.Nifti1Image(mask_data.astype(np.uint8), affine=src_img.affine)
    nib.save(mask_img, str(cache_mask_path))

    return mask_data > 0


def crop_xy_padding(
    vol: np.ndarray, boundary: float = -1000.0, atol: float = 1e-3
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    is_boundary = np.isclose(vol, boundary, atol=atol)

    keep_x = ~np.all(is_boundary, axis=(1, 2))
    keep_y = ~np.all(is_boundary, axis=(0, 2))

    if not np.any(keep_x) or not np.any(keep_y):
        # Fully boundary volume (unlikely). Return unchanged.
        return vol, (0, vol.shape[0], 0, vol.shape[1])

    x_idx = np.where(keep_x)[0]
    y_idx = np.where(keep_y)[0]
    x0, x1 = int(x_idx[0]), int(x_idx[-1]) + 1
    y0, y1 = int(y_idx[0]), int(y_idx[-1]) + 1
    return vol[x0:x1, y0:y1, :], (x0, x1, y0, y1)


def window_to_uint8(vol: np.ndarray, low: float, high: float) -> np.ndarray:
    if high <= low:
        raise ValueError(f"Window upper must be > lower, got {low}, {high}")
    vol = np.clip(vol, low, high)
    vol = (vol - low) / (high - low)
    return np.round(vol * 255.0).astype(np.uint8)


def liver_z_indices(mask: np.ndarray, min_liver_voxels_per_slice: int) -> np.ndarray:
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got {mask.shape}")
    voxels_per_z = np.sum(mask > 0, axis=(0, 1))
    return np.where(voxels_per_z >= int(min_liver_voxels_per_slice))[0]


def sample_from_candidates(candidates: np.ndarray, n: int = 36) -> np.ndarray:
    if n <= 0:
        raise ValueError("n must be > 0")
    if candidates.size == 0:
        raise ValueError("No candidate slice indices provided")
    pos = np.round(np.linspace(0, candidates.size - 1, num=n)).astype(int)
    return candidates[pos]


def make_6x6_grid(vol_uint8: np.ndarray, indices: np.ndarray) -> Image.Image:
    # vol_uint8 is (X, Y, Z). Convert to per-slice (Z, X, Y).
    slices = np.transpose(vol_uint8, (2, 0, 1))
    chosen = slices[indices]
    _, h, w = chosen.shape

    canvas = np.zeros((6 * h, 6 * w), dtype=np.uint8)
    for i in range(chosen.shape[0]):
        r, c = divmod(i, 6)
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = np.rot90(chosen[i])
    return Image.fromarray(canvas, mode="L")


def process_phase(
    mrn: str,
    accn: str,
    phase_dir: Path,
    output_png: Path,
    cache_mask_path: Path,
    totalseg_home_dir: Path,
    totalseg_weights_path: Path,
    boundary: float,
    window_low: float,
    window_high: float,
    min_liver_voxels_per_slice: int,
    min_z_slices_for_seg: int,
    totalseg_device: str,
    totalseg_fast: bool,
    force_resegment: bool,
    overwrite: bool,
) -> PhaseResult:
    phase = phase_dir.name
    if output_png.exists() and not overwrite:
        return PhaseResult(
            mrn=mrn,
            accn=accn,
            phase=phase,
            status="exists",
            series_path="",
            output_png=str(output_png),
            original_shape="",
            cropped_shape="",
            crop_bbox_xy="",
            liver_slice_count=0,
            liver_slice_range="",
            selected_slice_indices="",
            error="Output exists (use --overwrite to replace)",
        )

    nifti_paths = list_nifti_files(phase_dir)
    if not nifti_paths:
        return PhaseResult(
            mrn=mrn,
            accn=accn,
            phase=phase,
            status="skipped",
            series_path="",
            output_png=str(output_png),
            original_shape="",
            cropped_shape="",
            crop_bbox_xy="",
            liver_slice_count=0,
            liver_slice_range="",
            selected_slice_indices="",
            error="No NIfTI files in phase folder",
        )

    valid_nifti_paths: List[Path] = []
    invalid_reasons: List[str] = []
    for p in nifti_paths:
        is_valid, reason = validate_3d_series(
            p, min_z_slices=min_z_slices_for_seg
        )
        if is_valid:
            valid_nifti_paths.append(p)
        else:
            invalid_reasons.append(reason)

    if not valid_nifti_paths:
        short_reasons = invalid_reasons[:3]
        details = "; ".join(short_reasons) if short_reasons else "Unknown reason"
        if len(invalid_reasons) > len(short_reasons):
            details = f"{details}; ... (+{len(invalid_reasons) - len(short_reasons)} more)"
        return PhaseResult(
            mrn=mrn,
            accn=accn,
            phase=phase,
            status="skipped",
            series_path="",
            output_png=str(output_png),
            original_shape="",
            cropped_shape="",
            crop_bbox_xy="",
            liver_slice_count=0,
            liver_slice_range="",
            selected_slice_indices="",
            error=f"No valid 3D NIfTI series in phase folder ({details})",
        )

    best_series = pick_best_series(valid_nifti_paths)
    if best_series is None:
        return PhaseResult(
            mrn=mrn,
            accn=accn,
            phase=phase,
            status="error",
            series_path="",
            output_png=str(output_png),
            original_shape="",
            cropped_shape="",
            crop_bbox_xy="",
            liver_slice_count=0,
            liver_slice_range="",
            selected_slice_indices="",
            error="Could not pick a valid NIfTI series",
        )

    try:
        vol = load_volume(best_series)
        orig_shape = tuple(int(x) for x in vol.shape)
        liver_mask = run_liver_segmentation(
            series_path=best_series,
            cache_mask_path=cache_mask_path,
            totalseg_home_dir=totalseg_home_dir,
            totalseg_weights_path=totalseg_weights_path,
            device=totalseg_device,
            fast=totalseg_fast,
            force_resegment=force_resegment,
        )
        if liver_mask.shape != vol.shape:
            raise ValueError(
                f"Liver mask shape {liver_mask.shape} does not match CT shape {vol.shape}"
            )
        liver_z = liver_z_indices(
            liver_mask, min_liver_voxels_per_slice=min_liver_voxels_per_slice
        )
        if liver_z.size == 0:
            raise ValueError("No liver-positive z slices detected by TotalSegmentator")

        cropped, bbox = crop_xy_padding(vol, boundary=boundary)
        cropped_shape = tuple(int(x) for x in cropped.shape)
        vol_uint8 = window_to_uint8(cropped, low=window_low, high=window_high)
        indices = sample_from_candidates(liver_z, n=36)
        grid_img = make_6x6_grid(vol_uint8, indices)

        output_png.parent.mkdir(parents=True, exist_ok=True)
        grid_img.save(output_png)

        return PhaseResult(
            mrn=mrn,
            accn=accn,
            phase=phase,
            status="ok",
            series_path=str(best_series),
            output_png=str(output_png),
            original_shape=str(orig_shape),
            cropped_shape=str(cropped_shape),
            crop_bbox_xy=str(bbox),
            liver_slice_count=int(liver_z.size),
            liver_slice_range=f"{int(liver_z.min())}-{int(liver_z.max())}",
            selected_slice_indices=json.dumps(indices.tolist()),
            error="",
        )
    except Exception as e:
        return PhaseResult(
            mrn=mrn,
            accn=accn,
            phase=phase,
            status="error",
            series_path=str(best_series),
            output_png=str(output_png),
            original_shape="",
            cropped_shape="",
            crop_bbox_xy="",
            liver_slice_count=0,
            liver_slice_range="",
            selected_slice_indices="",
            error=str(e),
        )


def iter_phase_dirs(exam_dir: Path) -> Iterable[Path]:
    for p in sorted(exam_dir.iterdir()):
        if p.is_dir():
            yield p


def run(
    csv_path: Path,
    data_root: Path,
    output_dir: Path,
    boundary: float,
    window_low: float,
    window_high: float,
    min_liver_voxels_per_slice: int,
    min_z_slices_for_seg: int,
    totalseg_cache_dir: Path,
    totalseg_home_dir: Path,
    totalseg_weights_path: Path,
    totalseg_device: str,
    totalseg_fast: bool,
    force_resegment: bool,
    overwrite: bool,
    limit: Optional[int],
    offset: int,
    only_mrn: Optional[str],
    only_accn: Optional[str],
) -> List[PhaseResult]:
    exams = load_exam_list(csv_path)

    if only_mrn is not None:
        exams = [x for x in exams if x[0] == only_mrn]
    if only_accn is not None:
        exams = [x for x in exams if x[1] == only_accn]

    if offset > 0:
        exams = exams[offset:]
    if limit is not None:
        exams = exams[:limit]

    results: List[PhaseResult] = []
    for idx, (mrn, accn) in enumerate(exams, start=1):
        exam_dir = data_root / mrn / f"ct_{accn}"
        try:
            if not exam_dir.exists():
                results.append(
                    PhaseResult(
                        mrn=mrn,
                        accn=accn,
                        phase="",
                        status="missing_exam",
                        series_path="",
                        output_png="",
                        original_shape="",
                        cropped_shape="",
                        crop_bbox_xy="",
                        liver_slice_count=0,
                        liver_slice_range="",
                        selected_slice_indices="",
                        error=f"Missing exam folder: {exam_dir}",
                    )
                )
                print(f"[{idx}/{len(exams)}] missing exam: MRN={mrn} ACCN={accn}")
                continue

            phase_dirs = list(iter_phase_dirs(exam_dir))
            if not phase_dirs:
                results.append(
                    PhaseResult(
                        mrn=mrn,
                        accn=accn,
                        phase="",
                        status="no_phase",
                        series_path="",
                        output_png="",
                        original_shape="",
                        cropped_shape="",
                        crop_bbox_xy="",
                        liver_slice_count=0,
                        liver_slice_range="",
                        selected_slice_indices="",
                        error=f"No phase subfolders in {exam_dir}",
                    )
                )
                print(f"[{idx}/{len(exams)}] no phases: MRN={mrn} ACCN={accn}")
                continue

            print(
                f"[{idx}/{len(exams)}] processing MRN={mrn} ACCN={accn} "
                f"phases={len(phase_dirs)}"
            )
            for phase_dir in phase_dirs:
                phase_name = phase_dir.name
                output_png = (
                    output_dir / f"ct_{accn}" / f"{safe_name(phase_name)}_6x6.png"
                )
                cache_mask_path = (
                    totalseg_cache_dir
                    / mrn
                    / f"ct_{accn}"
                    / safe_name(phase_name)
                    / "liver_mask.nii.gz"
                )
                try:
                    result = process_phase(
                        mrn=mrn,
                        accn=accn,
                        phase_dir=phase_dir,
                        output_png=output_png,
                        cache_mask_path=cache_mask_path,
                        totalseg_home_dir=totalseg_home_dir,
                        totalseg_weights_path=totalseg_weights_path,
                        boundary=boundary,
                        window_low=window_low,
                        window_high=window_high,
                        min_liver_voxels_per_slice=min_liver_voxels_per_slice,
                        min_z_slices_for_seg=min_z_slices_for_seg,
                        totalseg_device=totalseg_device,
                        totalseg_fast=totalseg_fast,
                        force_resegment=force_resegment,
                        overwrite=overwrite,
                    )
                except Exception as e:
                    # Defensive fallback: keep batch processing even if a phase raises unexpectedly.
                    result = PhaseResult(
                        mrn=mrn,
                        accn=accn,
                        phase=phase_name,
                        status="error",
                        series_path="",
                        output_png=str(output_png),
                        original_shape="",
                        cropped_shape="",
                        crop_bbox_xy="",
                        liver_slice_count=0,
                        liver_slice_range="",
                        selected_slice_indices="",
                        error=f"Unhandled phase exception: {e}",
                    )
                print(
                    f"  - phase={phase_name:<18} status={result.status:<8} "
                    f"out={output_png.name}"
                )
                results.append(result)
        except Exception as e:
            # Defensive fallback: keep batch processing even if an exam raises unexpectedly.
            results.append(
                PhaseResult(
                    mrn=mrn,
                    accn=accn,
                    phase="",
                    status="error",
                    series_path="",
                    output_png="",
                    original_shape="",
                    cropped_shape="",
                    crop_bbox_xy="",
                    liver_slice_count=0,
                    liver_slice_range="",
                    selected_slice_indices="",
                    error=f"Unhandled exam exception in {exam_dir}: {e}",
                )
            )
            print(f"[{idx}/{len(exams)}] exam error: MRN={mrn} ACCN={accn} error={e}")
            continue
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert CT volumes to 6x6 grid images per phase."
    )
    parser.add_argument("--csv-path", type=Path, default=Path(DEFAULT_CSV))
    parser.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))

    parser.add_argument("--boundary", type=float, default=-1000.0)
    parser.add_argument("--window-low", type=float, default=-100.0)
    parser.add_argument("--window-high", type=float, default=200.0)
    parser.add_argument("--min-liver-voxels-per-slice", type=int, default=10)
    parser.add_argument(
        "--min-z-slices-for-seg",
        type=int,
        default=3,
        help="Skip series with fewer than this many z slices before segmentation.",
    )
    parser.add_argument("--totalseg-cache-dir", type=Path, default=None)
    parser.add_argument("--totalseg-home-dir", type=Path, default=None)
    parser.add_argument("--totalseg-weights-path", type=Path, default=None)
    parser.add_argument("--totalseg-device", type=str, default="gpu")
    parser.add_argument("--totalseg-fast", action="store_true")
    parser.add_argument("--force-resegment", action="store_true")

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--only-mrn", type=str, default=None)
    parser.add_argument("--only-accn", type=str, default=None)

    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="Override the canonical preparation summary CSV path",
    )
    parser.add_argument(
        "--summary-jsonl",
        type=Path,
        default=None,
        help="Override the canonical preparation summary JSONL path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    totalseg_cache_dir = args.totalseg_cache_dir or (DEFAULT_CACHE_ROOT / "totalseg_cache")
    totalseg_cache_dir.mkdir(parents=True, exist_ok=True)
    totalseg_home_dir = args.totalseg_home_dir or (DEFAULT_CACHE_ROOT / "totalseg_home")
    default_weights = Path.home() / ".totalsegmentator" / "nnunet" / "results"
    if args.totalseg_weights_path is not None:
        totalseg_weights_path = args.totalseg_weights_path
    elif default_weights.exists():
        totalseg_weights_path = default_weights
    else:
        totalseg_weights_path = totalseg_home_dir / "nnunet" / "results"

    results = run(
        csv_path=args.csv_path,
        data_root=args.data_root,
        output_dir=args.output_dir,
        boundary=args.boundary,
        window_low=args.window_low,
        window_high=args.window_high,
        min_liver_voxels_per_slice=args.min_liver_voxels_per_slice,
        min_z_slices_for_seg=args.min_z_slices_for_seg,
        totalseg_cache_dir=totalseg_cache_dir,
        totalseg_home_dir=totalseg_home_dir,
        totalseg_weights_path=totalseg_weights_path,
        totalseg_device=args.totalseg_device,
        totalseg_fast=args.totalseg_fast,
        force_resegment=args.force_resegment,
        overwrite=args.overwrite,
        limit=args.limit,
        offset=args.offset,
        only_mrn=args.only_mrn,
        only_accn=args.only_accn,
    )

    summary_csv = args.summary_csv or (DEFAULT_PREP_ROOT / "ct_grid_summary.csv")
    summary_jsonl = args.summary_jsonl or (DEFAULT_PREP_ROOT / "ct_grid_summary.jsonl")
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_jsonl.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([asdict(r) for r in results]).to_csv(summary_csv, index=False)
    with open(summary_jsonl, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    ok = sum(r.status == "ok" for r in results)
    exists = sum(r.status == "exists" for r in results)
    skipped = sum(r.status in {"skipped", "missing_exam", "no_phase"} for r in results)
    err = sum(r.status == "error" for r in results)
    print(
        "\nDone.\n"
        f"  total phase records: {len(results)}\n"
        f"  ok: {ok}\n"
        f"  exists: {exists}\n"
        f"  skipped/missing: {skipped}\n"
        f"  error: {err}\n"
        f"  summary_csv: {summary_csv}\n"
        f"  summary_jsonl: {summary_jsonl}\n"
    )


if __name__ == "__main__":
    main()

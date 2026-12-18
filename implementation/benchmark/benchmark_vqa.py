#!/usr/bin/env python3
"""
Universal VLM benchmark for medical imaging MCQ datasets.

Input:  Unified JSON produced by convert_general.py / convert_specific.py.
Config: YAML file (see config_mri.yaml / config_ct.yaml).

Supported image modes
---------------------
  nifti  NIfTI volumes on disk → converted to slice-grid PIL images at runtime.
  pil    PNG/JPEG image files read directly from disk.

Usage
-----
  python benchmark_vqa.py config_mri.yaml
  python benchmark_vqa.py config_mri.yaml --limit-cases 20
  python benchmark_vqa.py config_mri.yaml --force-overwrite
  python benchmark_vqa.py config_mri.yaml --prepare-only
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

_STREAM_LOCK = threading.Lock()

import nibabel as nib
import numpy as np
import yaml
from openai import AzureOpenAI, OpenAI
from PIL import Image
from pydantic import BaseModel, Field
try:
    from anthropic import AnthropicBedrock
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    _ANTHROPIC_AVAILABLE = False


# ---------------------------------------------------------------------------
# Pydantic response schema
# ---------------------------------------------------------------------------

class MCQResponse(BaseModel):
    rationale: str = Field(..., description="Step-by-step imaging-grounded reasoning.")
    final_answer: Literal["A", "B", "C", "D", "E"] = Field(
        ..., description="Single uppercase option letter."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Universal VLM benchmark for medical imaging MCQs.")
    p.add_argument("config", help="Path to YAML config file")
    p.add_argument("--force-overwrite", action="store_true",
                   help="Re-run all questions, ignoring existing results")
    p.add_argument("--limit-cases", type=int,
                   help="Override limit_cases from config")
    p.add_argument("--sample-mode", choices=["case", "question"],
                   help="Override sample_mode from config: 'case' takes whole "
                        "cases until cumulative questions hit sample_questions; "
                        "'question' randomly samples individual questions, "
                        "covering more cases.")
    p.add_argument("--prepare-only", action="store_true",
                   help="Build and save benchmark payloads without calling the model")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(__file__).resolve().parents[1]
    for key, directory, env in [
        ("input_file", "datasets", "VQA_DATASETS_DIR"),
        ("output_file", "artifacts", "VQA_ARTIFACTS_DIR"),
    ]:
        prefix = f"../{directory}/"
        if str(cfg.get(key, "")).startswith(prefix):
            base = Path(os.getenv(env, root / directory))
            cfg[key] = str(base / cfg[key][len(prefix):])
    alias = cfg.get("model_name", "")
    variable = "VQA_MODEL_" + re.sub("[^A-Z0-9]", "_", alias.upper())
    if alias and os.getenv(variable):
        cfg["model_name"] = os.environ[variable]
    return cfg


# ---------------------------------------------------------------------------
# OpenAI client
# ---------------------------------------------------------------------------



def get_client(cfg: Dict[str, Any]) -> Any:
    """Create the API client based on the explicit 'backend' config key.

    backend: vllm   — local vLLM server (OpenAI-compatible, localhost)
    backend: openai — Azure OpenAI
    backend: claude — AWS Bedrock via AnthropicBedrock
    """
    backend = cfg.get("backend", "").lower()
    model_name = cfg["model_name"]

    if backend == "claude":
        if not _ANTHROPIC_AVAILABLE:
            raise RuntimeError("Install the 'anthropic' package for backend: claude.")
        endpoint = os.getenv("AWS_ENDPOINT")
        print(f"[backend=claude] AnthropicBedrock: {model_name}")
        return AnthropicBedrock(
            aws_access_key=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            aws_region=os.getenv("AWS_REGION"),
            **({"base_url": endpoint} if endpoint else {}),
        )

    if backend == "openai":
        api_key = os.getenv("AZURE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "AZURE_API_KEY is not set. The launcher script must export it "
                "from your chosen system variable (e.g. AZURE_API_KEY) "
                "before invoking this program."
            )
        endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
        print(f"[backend=openai] AzureOpenAI: {model_name}")
        return AzureOpenAI(
            api_key=api_key,
            api_version=cfg.get("azure_api_version", "2024-12-01-preview"),
            azure_endpoint=endpoint,
        )

    if backend == "vllm":
        port = cfg.get("llm_port", 8000)
        print(f"[backend=vllm] local vLLM: {model_name} (port {port})")
        return OpenAI(base_url=os.getenv("VQA_VLLM_URL", f"http://localhost:{port}/v1"), api_key=os.getenv("VQA_API_KEY", "EMPTY"))

    raise ValueError(
        f"Unknown backend '{backend}'. Must be one of: vllm, openai, claude.\n"
        "Add 'backend: <value>' to your config YAML."
    )


# ---------------------------------------------------------------------------
# Path utilities
# ---------------------------------------------------------------------------

def normalize_path(path_str: str) -> Path:
    """Resolve relative images or remap an old mount."""
    path = Path(path_str).expanduser()
    base = os.getenv("VQA_IMAGE_ROOT")
    previous = os.getenv("VQA_OLD_IMAGE_ROOT")
    if base and not path.is_absolute():
        return Path(base) / path
    if base and previous and path.is_relative_to(previous):
        return Path(base) / path.relative_to(previous)
    return path


# ---------------------------------------------------------------------------
# NIfTI → grid image conversion
# ---------------------------------------------------------------------------

def _slices_to_grids(norm: np.ndarray, grid_size: int = 6) -> List[Image.Image]:
    """Arrange D pre-normalised uint8 slices (D,H,W) into 6×6 grid images."""
    d, h, w = norm.shape
    # Slices are rot90'd before placement, which swaps H/W. Size the canvas
    # with the post-rotation dims so non-square volumes (H != W) tile correctly.
    rh, rw = w, h
    slices_per_grid = grid_size * grid_size
    images: List[Image.Image] = []
    n_grids = max(1, (d + slices_per_grid - 1) // slices_per_grid)
    for grid_idx in range(n_grids):
        canvas = np.zeros((grid_size * rh, grid_size * rw), dtype=np.uint8)
        start = grid_idx * slices_per_grid
        end = min(start + slices_per_grid, d)
        for idx in range(start, end):
            local = idx - start
            row, col = divmod(local, grid_size)
            canvas[row * rh:(row + 1) * rh, col * rw:(col + 1) * rw] = np.rot90(norm[idx])
        images.append(Image.fromarray(canvas, mode="L"))
    return images


def mri_to_grid_images(mri_volume: np.ndarray, crop: int = 30) -> List[Image.Image]:
    """
    Convert a 3-D NIfTI volume (H×W×D) into up to 4 grayscale 6×6-slice grid images.
    Returns a list of PIL.Image objects (mode="L").
    """
    vol = mri_volume.transpose(2, 0, 1)           # (H, W, D) → (D, H, W)
    vol = vol[:, crop:-crop, crop:-crop]           # crop border
    vol = vol[:144]                                # cap at 4 × 36 slices

    d, h, w = vol.shape
    if vol.max() != vol.min():
        norm = ((vol - vol.min()) / (vol.max() - vol.min()) * 255).astype(np.uint8)
    else:
        norm = vol.astype(np.uint8)

    return _slices_to_grids(norm)


def ct_to_grid_images(
    ct_volume: np.ndarray,
    crop: int = 5,
    n_slices: int = 144,
    ct_window: Tuple[float, float] = (-1200.0, 200.0),
) -> List[Image.Image]:
    """
    Convert a 3-D CT volume (H×W×D) into up to 4 grayscale 6×6-slice grid images.

    Key differences from mri_to_grid_images:
      1. Uniform sampling across the full depth (no truncation).
      2. HU windowing instead of min-max normalisation.
      3. Smaller default crop (lung FOV is tighter than brain MRI).
    """
    vol = ct_volume.transpose(2, 0, 1)  # (H, W, D) → (D, H, W)
    if crop > 0:
        vol = vol[:, crop:-crop, crop:-crop]

    d, h, w = vol.shape
    if d > n_slices:
        indices = np.linspace(0, d - 1, n_slices, dtype=int)
        vol = vol[indices]
    elif d < n_slices:
        pass  # fewer slices than budget — use all

    wl, wh = ct_window
    vol = np.clip(vol, wl, wh)
    norm = ((vol - wl) / (wh - wl) * 255).astype(np.uint8)

    return _slices_to_grids(norm)


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def _convert_volume(data: np.ndarray, cfg: Dict[str, Any]) -> List[Image.Image]:
    """Apply nifti_mode-appropriate conversion to grid images."""
    nifti_mode = cfg.get("nifti_mode", "mri")
    crop = cfg.get("nifti_crop", 30 if nifti_mode == "mri" else 5)
    skip = cfg.get("nifti_skip_slices", 11)
    max_slices = cfg.get("max_slices", 800)
    data = data[:, :, skip:]

    if data.shape[2] > max_slices:
        raise ValueError(f"Volume has {data.shape[2]} slices (>{max_slices}), likely bad data — skipping")

    if nifti_mode == "ct_lung":
        ct_window = tuple(cfg.get("ct_window", [-1200, 200]))
        n_slices = cfg.get("ct_n_slices", 144)
        return ct_to_grid_images(data, crop=crop, n_slices=n_slices, ct_window=ct_window)
    return mri_to_grid_images(data, crop=crop)


def _load_nifti_grids(path: str, cfg: Dict[str, Any]) -> List[Image.Image]:
    image = nib.load(path)
    if not cfg.get("nifti_select_before_scaling"):
        return _convert_volume(image.get_fdata(), cfg)

    mode = cfg.get("nifti_mode", "mri")
    skip = cfg.get("nifti_skip_slices", 11)
    depth = image.shape[2] - skip
    maximum = cfg.get("max_slices", 800)
    if depth > maximum:
        raise ValueError(f"Volume has {depth} slices (>{maximum}), likely bad data — skipping")
    if mode == "ct_lung" and depth > cfg.get("ct_n_slices", 144):
        budget = cfg.get("ct_n_slices", 144)
        slices = skip + np.linspace(0, depth - 1, budget, dtype=int)
    else:
        stop = min(image.shape[2], skip + 144) if mode == "mri" else image.shape[2]
        slices = slice(skip, stop)
    proxy = image.dataobj
    selected = proxy.get_unscaled()[:, :, slices]
    scaled = nib.volumeutils.apply_read_scaling(selected, np.float64(proxy.slope), np.float64(proxy.inter))
    data = np.asarray(scaled, dtype=np.float64)
    return _convert_volume(data, cfg | {"nifti_skip_slices": 0})


def load_images_nifti(
    img_path: str,
    required_types: List[str],
    cfg: Dict[str, Any],
) -> List[Image.Image]:
    """Load NIfTI files and convert to slice-grid images.

    img_path can be a directory (glob with nifti_patterns) or a direct .nii.gz
    file path (loaded directly, ignoring nifti_patterns).
    """
    resolved = normalize_path(img_path)
    images: List[Image.Image] = []

    if resolved.is_file():
        images.extend(_load_nifti_grids(str(resolved), cfg))
    else:
        patterns: Dict[str, str] = cfg.get(
            "nifti_patterns", {"T1": "*T1c_bias.nii.gz", "T2": "*FLAIR_bias.nii.gz"}
        )
        for img_type in required_types:
            pattern = patterns.get(img_type)
            if not pattern:
                continue
            matches = glob(str(resolved / pattern))
            if not matches:
                continue
            images.extend(_load_nifti_grids(matches[0], cfg))

    return images


def _pil_slices_to_grid(
    slice_paths: List[str],
    max_edge: int,
    grid_size: int = 6,
) -> List[Image.Image]:
    """Load individual slice PNGs, resize, and assemble into 6×6 grid images."""
    slices: List[Image.Image] = []
    for p in slice_paths:
        with Image.open(p) as img:
            img = img.convert("L")
            w, h = img.size
            scale = max_edge / max(w, h)
            if scale < 1.0:
                img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
            slices.append(img)

    if not slices:
        return []

    sw, sh = slices[0].size
    slices_per_grid = grid_size * grid_size
    grids: List[Image.Image] = []
    for start in range(0, len(slices), slices_per_grid):
        batch = slices[start : start + slices_per_grid]
        canvas = Image.new("L", (grid_size * sw, grid_size * sh), 0)
        for idx, s in enumerate(batch):
            row, col = divmod(idx, grid_size)
            canvas.paste(s, (col * sw, row * sh))
        grids.append(canvas)
    return grids


def _tag(img: Image.Image, label: str) -> Image.Image:
    """Attach a phase_label attribute to a PIL Image."""
    img.phase_label = label  # type: ignore[attr-defined]
    return img


def load_images_pil(
    img_path: str,
    required_types: List[str],
    cfg: Dict[str, Any],
) -> List[Image.Image]:
    """Load PNG/JPEG images from img_path directory, one glob per required type.

    When a pattern matches multiple files (e.g. 36 individual slices), they are
    assembled into 6×6 grid images at runtime, with each slice resized so its
    longest edge is at most ``pil_max_edge`` (default 256) pixels.

    Each returned image has a ``.phase_label`` attribute (str) set to the
    RequiredImageType it belongs to, so callers can annotate it for the model.
    """
    pil_patterns: Dict[str, str] = cfg.get("pil_patterns", {})
    max_edge: int = cfg.get("pil_max_edge", 256)
    grid_size: int = cfg.get("pil_grid_size", 6)
    img_dir = normalize_path(img_path)
    images: List[Image.Image] = []

    for img_type in required_types:
        pattern = pil_patterns.get(img_type, pil_patterns.get("default", "*.png"))
        pattern = pattern.format(type=img_type)   # supports {type} substitution
        matches = sorted(glob(str(img_dir / pattern)))
        if len(matches) > 1:
            for grid in _pil_slices_to_grid(matches, max_edge, grid_size):
                images.append(_tag(grid, img_type))
        else:
            for path in matches:
                with Image.open(path) as img:
                    images.append(_tag(img.copy(), img_type))

    return images


def _resize_if_needed(images: List[Image.Image], max_size: Optional[int]) -> List[Image.Image]:
    """Resize images so longest edge does not exceed max_size."""
    if not max_size:
        return images
    out: List[Image.Image] = []
    for img in images:
        w, h = img.size
        if max(w, h) > max_size:
            scale = max_size / max(w, h)
            resized = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
            if hasattr(img, "phase_label"):
                resized.phase_label = img.phase_label  # type: ignore[attr-defined]
            out.append(resized)
        else:
            out.append(img)
    return out


def load_images(
    img_path: str,
    mode: str,
    required_types: List[str],
    cfg: Dict[str, Any],
) -> List[Image.Image]:
    if mode == "nifti":
        images = load_images_nifti(img_path, required_types, cfg)
    elif mode == "pil":
        images = load_images_pil(img_path, required_types, cfg)
    else:
        raise ValueError(f"Unknown image mode: {mode!r}. Expected 'nifti' or 'pil'.")
    return _resize_if_needed(images, cfg.get("max_image_size"))


# ---------------------------------------------------------------------------
# Image encoding + optional tile split
# ---------------------------------------------------------------------------

def _encode_pil(img: Image.Image) -> str:
    img = img.convert("L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def encode_images(images: List[Image.Image], grid_split: int) -> List[str]:
    """Optionally split each image into grid_split×grid_split tiles, then base64-encode."""
    urls: List[str] = []
    for img in images:
        if grid_split <= 1:
            urls.append(_encode_pil(img))
            continue
        w, h = img.size
        xs = [round(w * i / grid_split) for i in range(grid_split + 1)]
        ys = [round(h * i / grid_split) for i in range(grid_split + 1)]
        for row in range(grid_split):
            for col in range(grid_split):
                tile = img.crop((xs[col], ys[row], xs[col + 1], ys[row + 1]))
                urls.append(_encode_pil(tile))
    return urls


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

_MRI_TYPE_NAMES = {
    "T1": "T1-weighted Contrast-Enhanced (T1+C)",
    "T2": "T2 Fluid-Attenuated Inversion Recovery (T2-FLAIR)",
}


def build_system_message(cfg: Dict[str, Any], required_types: List[str]) -> str:
    prompt = cfg.get("system_prompt", "auto")
    if prompt != "auto":
        return prompt

    modality = cfg.get("modality", "MRI").upper()
    if modality == "MRI":
        type_names = " and ".join(_MRI_TYPE_NAMES.get(t, t) for t in required_types) or "MRI"
        return (
            f"You are a Board-Certified Neuro-radiologist specializing in neuro-oncology. "
            f"Your task is to examine the provided {type_names} MRI sequences of patients with "
            f"suspected brain tumors. Systematically analyze the imaging features (lesion location, "
            f"margins, enhancement pattern, mass effect, and surrounding edema). "
            f"Based on these radiological findings, answer the accompanying multiple-choice questions. "
            f"Ensure your choices are clinically grounded."
        )
    # CT / default
    grid_split = cfg.get("image_grid_split", 1)
    tile_note = (
        f" Each phase may be split into {grid_split * grid_split} sub-images "
        "provided in reading order from top-left to bottom-right."
        if grid_split > 1 else ""
    )
    return (
        "You are a board-certified abdominal radiologist specializing in liver CT. "
        f"Review the provided CT phase-grid images carefully.{tile_note} "
        "Answer the multiple-choice question using only the visible imaging findings. "
        "If the finding cannot be determined reliably, choose the explicit indeterminate "
        "or unknown option when present."
    )


def build_user_prompt(question: Dict[str, Any], grid_split: int) -> str:
    choices = question.get("choices") or {}
    option_lines = [f"{k}. {v}" for k, v in choices.items() if str(v).strip()]
    tile_note = (
        f"Images are split into {grid_split * grid_split} tiles "
        "in top-left to bottom-right order.\n\n"
        if grid_split > 1 else ""
    )
    return (
        f"Question:\n{question['question']}\n\n"
        f"Options:\n{chr(10).join(option_lines)}\n\n"
        f"Required image types: {', '.join(question.get('RequiredImageTypes', []))}\n\n"
        f"{tile_note}"
        "Return exactly one JSON object with no extra keys:\n"
        '{"rationale":"brief imaging-based reason","final_answer":"A"}\n'
        "Use the single best option letter. No markdown, no text outside the JSON. Minimal thinking process."
    )


# ---------------------------------------------------------------------------
# LLM output parsing
# ---------------------------------------------------------------------------

def _extract_candidate(obj: Any) -> Optional[Dict[str, Any]]:
    if isinstance(obj, dict):
        fa = obj.get("final_answer")
        if isinstance(fa, str) and re.fullmatch(r"[A-E]", fa.strip().upper()):
            rationale = (
                obj.get("rationale")
                or obj.get("reasoning")
                or obj.get("thought_process")
                or ""
            )
            return {"rationale": str(rationale), "final_answer": fa.strip().upper()}
        for v in obj.values():
            c = _extract_candidate(v)
            if c:
                return c
    elif isinstance(obj, list):
        for v in obj:
            c = _extract_candidate(v)
            if c:
                return c
    return None


def parse_llm_output(raw: str) -> Dict[str, Any]:
    try:
        return MCQResponse.model_validate_json(raw).model_dump()
    except Exception:
        pass
    obj = json.loads(raw)
    candidate = _extract_candidate(obj)
    if candidate:
        return MCQResponse.model_validate(candidate).model_dump()
    raise ValueError(f"Could not parse model output: {raw[:400]}")


# ---------------------------------------------------------------------------
# Model call
# ---------------------------------------------------------------------------

def _encode_images_anthropic(images: List[Image.Image], grid_split: int) -> List[Dict[str, Any]]:
    """Encode images into Anthropic content blocks (base64 source)."""
    blocks: List[Dict[str, Any]] = []
    for img in images:
        if grid_split <= 1:
            tiles = [img]
        else:
            w, h = img.size
            xs = [round(w * i / grid_split) for i in range(grid_split + 1)]
            ys = [round(h * i / grid_split) for i in range(grid_split + 1)]
            tiles = [
                img.crop((xs[col], ys[row], xs[col + 1], ys[row + 1]))
                for row in range(grid_split)
                for col in range(grid_split)
            ]
        for tile in tiles:
            tile = tile.convert("L")
            buf = io.BytesIO()
            tile.save(buf, format="PNG")
            data = base64.b64encode(buf.getvalue()).decode()
            blocks.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": data},
            })
    return blocks


def _call_model_anthropic(
    client: Any,
    cfg: Dict[str, Any],
    question: Dict[str, Any],
    images: List[Image.Image],
) -> Dict[str, Any]:
    model_name = cfg["model_name"]
    grid_split = cfg.get("image_grid_split", 1)
    max_tokens = cfg.get("max_tokens", 4096)
    required_types = question.get("RequiredImageTypes", [])

    user_content: List[Dict[str, Any]] = [
        {"type": "text", "text": build_user_prompt(question, grid_split)},
    ]
    for img in images:
        label = getattr(img, "phase_label", "")
        if label:
            user_content.append({"type": "text", "text": f"[Phase: {label}]"})
        user_content.extend(_encode_images_anthropic([img], grid_split))
    # Anthropic requires streaming for requests that may exceed 10 minutes
    # (triggered when max_tokens is large). Always use streaming to be safe.
    with client.messages.stream(
        model=model_name,
        max_tokens=max_tokens,
        system=build_system_message(cfg, required_types),
        messages=[{"role": "user", "content": user_content}],
    ) as stream:
        text = stream.get_final_text()
    return parse_llm_output(text)


def call_model(
    client: Any,
    cfg: Dict[str, Any],
    question: Dict[str, Any],
    images: List[Image.Image],
) -> Dict[str, Any]:
    if cfg.get("backend", "").lower() == "claude":
        return _call_model_anthropic(client, cfg, question, images)

    model_name = cfg["model_name"]
    grid_split = cfg.get("image_grid_split", 1)
    max_tokens = cfg.get("max_tokens", 4096)
    required_types = question.get("RequiredImageTypes", [])

    user_content: List[Dict[str, Any]] = [
        {"type": "text", "text": build_user_prompt(question, grid_split)}
    ]
    for img in images:
        label = getattr(img, "phase_label", "")
        if label:
            user_content.append({"type": "text", "text": f"[Phase: {label}]"})
        for url in encode_images([img], grid_split):
            user_content.append({"type": "image_url", "image_url": {"url": url, "detail": "auto"}})

    completion_kwargs = (
        {"max_completion_tokens": max_tokens}
        if cfg.get("backend") == "openai" or model_name.startswith("gpt-5")
        else {"max_tokens": max_tokens}
    )

    use_stream = bool(cfg.get("stream", False))
    enable_thinking = cfg.get("enable_thinking", None)  # None = use server default
    qid = question.get("question_id", "?")
    messages = [
        {"role": "system", "content": build_system_message(cfg, required_types)},
        {"role": "user", "content": user_content},
    ]

    # skip_special_tokens / chat_template_kwargs are vLLM-only extensions; Azure
    # OpenAI rejects unknown params with a 400, so only send them on vLLM.
    extra_body: Dict[str, Any] = {}
    if cfg.get("backend", "").lower() == "vllm":
        extra_body["skip_special_tokens"] = True
        if enable_thinking is not None:
            extra_body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

    if not use_stream:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            response_format={"type": "json_object"},
            extra_body=extra_body,
            **completion_kwargs,
        )
        return parse_llm_output(response.choices[0].message.content)

    # Streaming path: print deltas live so thinking is observable.
    # NOTE: response_format is intentionally omitted — guided JSON decoding can
    # collide with thinking-style outputs that emit reasoning before the JSON.
    stream = client.chat.completions.create(
        model=model_name,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=extra_body,
        **completion_kwargs,
    )

    parts: List[str] = []
    reasoning_parts: List[str] = []
    finish_reason: Optional[str] = None
    usage = None

    with _STREAM_LOCK:
        sys.stdout.write(f"\n===== [Q {qid}] stream start =====\n")
        sys.stdout.flush()

    for chunk in stream:
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        # vLLM exposes thinking via the reasoning parser. Field name varies
        # between versions / models: sometimes `reasoning_content`, sometimes
        # `reasoning`. Check both, and also fall back to dict-style access.
        rc = (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
        )
        if rc is None and hasattr(delta, "model_extra"):
            extra = delta.model_extra or {}
            rc = extra.get("reasoning_content") or extra.get("reasoning")
        if rc:
            reasoning_parts.append(rc)
            with _STREAM_LOCK:
                sys.stdout.write(rc)
                sys.stdout.flush()
        if delta and delta.content:
            parts.append(delta.content)
            with _STREAM_LOCK:
                sys.stdout.write(delta.content)
                sys.stdout.flush()
        if choice.finish_reason:
            finish_reason = choice.finish_reason

    full = "".join(parts)
    with _STREAM_LOCK:
        sys.stdout.write(
            f"\n===== [Q {qid}] stream end "
            f"(finish={finish_reason}, content_chars={len(full)}, "
            f"reasoning_chars={sum(len(r) for r in reasoning_parts)}) =====\n"
        )
        if usage is not None:
            sys.stdout.write(f"[Q {qid}] usage: {usage}\n")
        sys.stdout.flush()

    if finish_reason == "length":
        raise ValueError(
            f"[Q {qid}] hit max_tokens ({max_tokens}) before producing JSON. "
            f"content_chars={len(full)}, reasoning_chars={sum(len(r) for r in reasoning_parts)}"
        )

    return parse_llm_output(full)


# ---------------------------------------------------------------------------
# Per-question worker (runs in thread pool)
# ---------------------------------------------------------------------------

def process_question(
    client: Any,
    cfg: Dict[str, Any],
    case: Dict[str, Any],
    question: Dict[str, Any],
) -> Dict[str, Any]:
    question_id = question["question_id"]
    case_id = case["case_id"]

    try:
        images = load_images(
            case["img_path"],
            case.get("mode", "nifti"),
            question.get("RequiredImageTypes", []),
            cfg,
        )
    except Exception as e:
        return {"status": "error", "question_id": question_id, "case_id": case_id,
                "error": f"Image load error: {e}"}

    if not images:
        return {"status": "skipped", "question_id": question_id, "case_id": case_id,
                "error": f"No images found for {question.get('RequiredImageTypes')} in {case['img_path']}"}

    max_retries = cfg.get("max_retries", 3)
    debug = cfg.get("debug", False)
    last_error: Optional[Exception] = None

    for attempt in range(max_retries):
        try:
            llm_output = call_model(client, cfg, question, images)
            predicted = llm_output["final_answer"]
            return {
                "status": "success",
                "question_id": question_id,
                "case_id": case_id,
                "llm_answer": predicted,
                "llm_answer_text": (question.get("choices") or {}).get(predicted, ""),
                "llm_raw": llm_output,
                "is_correct": predicted == question.get("correct_answer"),
            }
        except Exception as exc:
            last_error = exc
            if debug:
                raise RuntimeError(
                    f"[debug] LLM error on {question_id} (attempt {attempt+1}): {exc}"
                ) from exc
            if attempt < max_retries - 1:
                time.sleep(2 * (attempt + 1))

    return {
        "status": "error",
        "question_id": question_id,
        "case_id": case_id,
        "error": f"LLM error after {max_retries} retries: {last_error}",
    }


# ---------------------------------------------------------------------------
# Results I/O and summary
# ---------------------------------------------------------------------------

def load_existing_results(path: Path) -> Dict[str, Dict[str, Any]]:
    """Return {question_id: question_dict} from an existing output file."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            q["question_id"]: q
            for case in data.get("cases", [])
            for q in case.get("questions", [])
            if q.get("question_id")
        }
    except Exception:
        return {}


def summarize(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    status_counts: Counter[str] = Counter()
    predicted: Counter[str] = Counter()
    groundtruth: Counter[str] = Counter()
    total_correct = total_scored = 0

    for case in cases:
        for q in case.get("questions", []):
            status_counts[str(q.get("status", "pending"))] += 1
            if ans := str(q.get("llm_answer", "")).strip().upper():
                predicted[ans] += 1
            if gt := str(q.get("correct_answer", "")).strip().upper():
                groundtruth[gt] += 1
            if q.get("status") == "success":
                total_scored += 1
                if q.get("is_correct"):
                    total_correct += 1

    return {
        "cases": len(cases),
        "questions": sum(len(c.get("questions", [])) for c in cases),
        "status_counts": dict(status_counts),
        "predicted_answer_counts": {k: predicted[k] for k in "ABCDE"},
        "groundtruth_answer_counts": {k: groundtruth[k] for k in "ABCDE"},
        "correct": total_correct,
        "scored": total_scored,
        "accuracy": (total_correct / total_scored) if total_scored else None,
    }


def save_results(output_path: Path, cfg: Dict[str, Any], cases: List[Dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    saved_cfg = {k: v for k, v in cfg.items() if k != "system_prompt"}
    payload = {"config": saved_cfg, "summary": summarize(cases), "cases": cases}
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _question_images_present(case_data: Dict[str, Any], q: Dict[str, Any],
                              cfg: Dict[str, Any]) -> bool:
    """True iff every RequiredImageType in this question has a file on disk."""
    img_dir = normalize_path(case_data["img_path"])
    if not img_dir.exists():
        return False
    mode = case_data.get("mode", "nifti")
    if mode == "nifti" and img_dir.is_file():
        return True  # single-file NIfTI; existence check above is enough
    pil_patterns = cfg.get("pil_patterns", {})
    nifti_patterns = cfg.get("nifti_patterns",
                              {"T1": "*T1c_bias.nii.gz", "T2": "*FLAIR_bias.nii.gz"})
    for img_type in q.get("RequiredImageTypes", []):
        if mode == "pil":
            pattern = pil_patterns.get(img_type, pil_patterns.get("default", "*.png"))
            pattern = pattern.format(type=img_type)
        else:
            pattern = nifti_patterns.get(img_type, "")
            if not pattern:
                continue
        if not glob(str(img_dir / pattern)):
            return False
    return True


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.force_overwrite:
        cfg["force_overwrite"] = True
    if args.limit_cases:
        cfg["limit_cases"] = args.limit_cases
    if args.sample_mode:
        cfg["sample_mode"] = args.sample_mode

    sample_mode = cfg.get("sample_mode", "case")
    if sample_mode not in ("case", "question"):
        raise ValueError(f"sample_mode must be 'case' or 'question', got {sample_mode!r}")

    # ── Load dataset ──────────────────────────────────────────────────────────
    with open(cfg["input_file"], encoding="utf-8") as f:
        dataset = json.load(f)
    question_type = dataset.get("question_type", "unknown")
    raw_cases = dataset["data"]

    # Stamp original question index FIRST so question_id stays stable even
    # when we subset questions below (valid_only filter, question-mode
    # sampling, resume across runs all rely on this).
    for case_data in raw_cases:
        for q_idx, q in enumerate(case_data.get("questions", [])):
            q["_orig_idx"] = q_idx

    # ── Filter by required-image presence ─────────────────────────────────────
    # In 'case' mode (legacy): drop a case if ANY of its questions is missing
    # images. In 'question' mode: drop only the specific questions that are
    # missing images, preserving the rest of the case.
    if cfg.get("valid_only", False):
        before_q = sum(len(c.get("questions", [])) for c in raw_cases)
        if sample_mode == "question":
            kept = []
            for case_data in raw_cases:
                valid_qs = [q for q in case_data.get("questions", [])
                            if _question_images_present(case_data, q, cfg)]
                if valid_qs:
                    cd = dict(case_data)
                    cd["questions"] = valid_qs
                    kept.append(cd)
            after_q = sum(len(c["questions"]) for c in kept)
            print(f"Valid-only (question level): {after_q}/{before_q} questions kept "
                  f"across {len(kept)}/{len(raw_cases)} cases")
            raw_cases = kept
        else:
            valid_cases = [
                cd for cd in raw_cases
                if all(_question_images_present(cd, q, cfg)
                       for q in cd.get("questions", []))
            ]
            print(f"Valid-only (case level): {len(valid_cases)}/{len(raw_cases)} cases retained")
            raw_cases = valid_cases

    # ── Existing predictions (also drives 'question' mode resume picking) ─────
    output_path = Path(cfg["output_file"])
    force_overwrite = cfg.get("force_overwrite", False)
    existing = {} if force_overwrite else load_existing_results(output_path)
    done_qids = {qid for qid, prev in existing.items() if prev.get("status") == "success"}

    # ── Downsample ────────────────────────────────────────────────────────────
    sample_questions = cfg.get("sample_questions")
    rng = random.Random(cfg.get("seed", 42))

    if cfg.get("limit_cases"):
        rng.shuffle(raw_cases)
        raw_cases = raw_cases[: cfg["limit_cases"]]
    elif sample_questions and sample_mode == "question":
        # Build a flat pool of questions, shuffle, then pick `sample_questions`
        # NEW (un-done) ones. All previously-answered questions are kept too,
        # so repeated runs accumulate (each adds ~sample_questions new items).
        pool: List[Tuple[Dict[str, Any], Dict[str, Any], str]] = []
        for case_data in raw_cases:
            case_id = Path(case_data["img_path"]).name
            for q in case_data.get("questions", []):
                qid = f"{case_id}__{q.get('field', 'q')}_{q['_orig_idx']}"
                pool.append((case_data, q, qid))
        rng.shuffle(pool)
        new_qids: set[str] = set()
        for _cd, _q, qid in pool:
            if qid in done_qids:
                continue
            if len(new_qids) >= sample_questions:
                break
            new_qids.add(qid)
        selected_qids = done_qids | new_qids
        # Subset cases & their questions to the selected set
        new_raw_cases = []
        for case_data in raw_cases:
            case_id = Path(case_data["img_path"]).name
            kept = [q for q in case_data["questions"]
                    if f"{case_id}__{q.get('field','q')}_{q['_orig_idx']}" in selected_qids]
            if kept:
                cd = dict(case_data)
                cd["questions"] = kept
                new_raw_cases.append(cd)
        raw_cases = new_raw_cases
        print(f"Question-mode sample: {len(new_qids)} new + {len(done_qids)} prior = "
              f"{sum(len(c['questions']) for c in raw_cases)} questions across "
              f"{len(raw_cases)} cases (target new: {sample_questions})")
    elif sample_questions:
        rng.shuffle(raw_cases)
        cumulative = 0
        cutoff = len(raw_cases)
        for i, case_data in enumerate(raw_cases):
            cumulative += len(case_data.get("questions", []))
            if cumulative >= sample_questions:
                cutoff = i + 1
                break
        raw_cases = raw_cases[:cutoff]
        print(f"Case-mode sample cap: {cutoff} cases, ~{cumulative} questions "
              f"(target: {sample_questions})")
    else:
        rng.shuffle(raw_cases)

    # ── Build case list with stable question_ids ──────────────────────────────
    cases: List[Dict[str, Any]] = []
    for case_data in raw_cases:
        case_id = Path(case_data["img_path"]).name
        questions = []
        for q in case_data.get("questions", []):
            q = dict(q)
            idx = q.pop("_orig_idx", len(questions))
            q["question_id"] = f"{case_id}__{q.get('field', 'q')}_{idx}"
            questions.append(q)
        cases.append({
            "case_id": case_id,
            "img_path": case_data["img_path"],
            "mode": case_data.get("mode", "nifti"),
            "questions": questions,
        })

    # ── Resume: merge previously completed predictions ────────────────────────
    if existing:
        for case in cases:
            for q in case["questions"]:
                prev = existing.get(q["question_id"])
                if prev:
                    for key in ("status", "llm_answer", "llm_answer_text", "llm_raw", "is_correct", "error"):
                        if key in prev:
                            q[key] = prev[key]

    if args.prepare_only:
        save_results(output_path, cfg, cases)
        print(json.dumps(summarize(cases), indent=2, ensure_ascii=False))
        return

    # ── Collect pending tasks ─────────────────────────────────────────────────
    tasks: List[Tuple[Dict[str, Any], Dict[str, Any]]] = [
        (case, q)
        for case in cases
        for q in case["questions"]
        if force_overwrite or not (q.get("status") == "success" and q.get("llm_answer"))
    ]

    print(f"Cases loaded : {len(cases)}  |  question_type: {question_type}")
    print(f"Tasks queued : {len(tasks)}")

    if not tasks:
        save_results(output_path, cfg, cases)
        print(json.dumps(summarize(cases), indent=2, ensure_ascii=False))
        return

    client = get_client(cfg)

    case_q_map: Dict[str, Dict[str, Dict[str, Any]]] = {
        case["case_id"]: {q["question_id"]: q for q in case["questions"]}
        for case in cases
    }
    save_interval = cfg.get("save_interval", 25)
    log_interval = cfg.get("log_interval", 10)
    debug = cfg.get("debug", False)
    total = len(tasks)
    completed = 0
    errors = 0
    t0 = time.time()

    def _fmt_seconds(s: float) -> str:
        s = int(s)
        return f"{s // 60}m{s % 60:02d}s"

    aborted = False
    with ThreadPoolExecutor(max_workers=cfg.get("max_workers", 8)) as executor:
        future_map = {
            executor.submit(process_question, client, cfg, case, q): (case["case_id"], q["question_id"])
            for case, q in tasks
        }

        for future in as_completed(future_map):
            try:
                result = future.result()
            except Exception as exc:
                # debug=true: process_question raised — save & stop immediately
                save_results(output_path, cfg, cases)
                raise SystemExit(f"\n[debug] Aborting on first LLM error:\n  {exc}") from exc

            q = case_q_map[result["case_id"]][result["question_id"]]
            q["status"] = result["status"]
            if result["status"] == "success":
                q["llm_answer"] = result["llm_answer"]
                q["llm_answer_text"] = result["llm_answer_text"]
                q["llm_raw"] = result["llm_raw"]
                q["is_correct"] = result["is_correct"]
                q.pop("error", None)
            else:
                errors += 1
                q["error"] = result["error"]
                q.pop("llm_answer", None)

            completed += 1
            if completed % save_interval == 0:
                save_results(output_path, cfg, cases)

            if completed % log_interval == 0 or completed == total:
                elapsed = time.time() - t0
                speed = completed / elapsed if elapsed > 0 else 0
                eta = (total - completed) / speed if speed > 0 else float("inf")
                eta_str = _fmt_seconds(eta) if eta != float("inf") else "?"
                print(
                    f"[{completed}/{total}]  elapsed={_fmt_seconds(elapsed)}"
                    f"  speed={speed:.2f} q/s  ETA={eta_str}  errors={errors}"
                )

    save_results(output_path, cfg, cases)
    print(json.dumps(summarize(cases), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

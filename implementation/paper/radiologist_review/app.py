"""Local, independent radiologist review of benchmark image answerability."""

import argparse
import csv
import hmac
import io
import json
import os
import random
import secrets
import sqlite3
import string
import sys
from collections import defaultdict
from functools import lru_cache
from glob import glob
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATE = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "radiologist_review"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "benchmark"))
import benchmark_vqa as benchmark

EVIDENCE = {}
ITEMS: dict[str, dict] = {}

COHORTS = {
    "liver_ct": ("Liver CT", "liver_ct"),
    "liver_mri": ("Liver MRI", "liver_mri"),
    "lung_ct": ("Lung CT", "lung"),
    "pdgm_new": ("Brain MRI · Public PDGM", "pdgm_new"),
    "brain_mri_new": ("Brain MRI · In-house", "brain_new"),
}
TYPES = {"general": "RADS-style", "specific": "Report-derived"}
MAIN_MODELS = ("claude", "gpt52", "gemma27", "gemma4", "qwen3")
COMPARISON_MODELS = ("claude", "gpt52", "gemma27")
SEED = 42
# Audit items per cohort and question type; each cohort shows one item per patient.
PER_TYPE = 25
REFERENCE_CHECKS = {"correct", "incorrect", "cannot_verify"}
QUALITY_FLAGS = ("ambiguous", "poor_choices", "limited_relevance")
FAILURE_REASONS = {
    "limited_detail": "Insufficient image detail or coverage",
    "missing_sequence": "Missing required sequence or phase",
    "missing_context": "Requires prior imaging or clinical context",
    "unclear_question": "Unclear question or answer choices",
    "reference_unsupported": "Reference answer conflicts with the imaging findings",
    "other": "Other",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def candidates(dataset, config_name):
    base = Path(os.getenv("VQA_DATASETS_DIR", ROOT / "datasets")) / dataset
    with (base / "manifests/cases.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    subjects = {
        (row["relative_path"] if dataset == "pdgm_new" else row["case_id"]):
        (row["case_id"] if dataset == "pdgm_new" else row["subject_id"])
        for row in rows
    }
    brain_root = Path(os.environ.get(
        "BRAIN_MRI_NIFTI_ROOT", "brain_series"
    ))
    pools = {kind: defaultdict(list) for kind in TYPES}
    for kind, pool in pools.items():
        config = ROOT / "benchmark/config" / config_name / f"config_{config_name}_claude_{kind}.yaml"
        cfg = benchmark.load_config(str(config))
        source = (ROOT / "benchmark" / cfg["input_file"]).resolve()
        for case in read_json(source)["data"]:
            path = benchmark.normalize_path(case["img_path"])
            mode = case["mode"]
            key = path.parent.name if dataset == "lung_ct" else path.name
            subject = subjects.get(key)
            if dataset == "brain_mri_new":
                # Match the exact patient, accession and original series filename.
                subject = path.parts[-3]
                if subjects.get(path.parent.name) != subject:
                    continue
                if not path.is_file():
                    path = brain_root.joinpath(*path.parts[-3:])
                if not path.is_file():
                    continue
            if not subject or not path.exists():
                continue
            for index, q in enumerate(case["questions"]):
                required = q.get("RequiredImageTypes", [])
                choices = q.get("choices") or {}
                if not q.get("is_valid", True) or q.get("correct_answer") not in choices:
                    continue
                if not q.get("question", "").strip():
                    continue
                if not (mode == "nifti" and path.is_file()):
                    if not required or not all(image_files(path, mode, label, cfg) for label in required):
                        continue
                pool[subject].append({
                    "dataset": dataset, "type": kind, "patient_key": subject,
                    "source": str(source.relative_to(Path(os.getenv("VQA_DATASETS_DIR", ROOT / "datasets")).resolve())), "source_index": index,
                    "source_question_id": q.get("question_id"),
                    "question": q["question"], "choices": choices,
                    "answer": q["correct_answer"], "path": str(path), "mode": mode,
                    "required": required, "config": str(config.relative_to(ROOT)),
                })
    return pools


def image_files(path, mode, label, cfg):
    if mode == "pil":
        patterns = cfg.get("pil_patterns", {})
        pattern = patterns.get(label, patterns.get("default", "*.png")).format(type=label)
    else:
        pattern = cfg.get("nifti_patterns", {
            "T1": "*T1c_bias.nii.gz", "T2": "*FLAIR_bias.nii.gz",
        }).get(label)
    return [file for file in glob(str(path / pattern)) if Path(file).is_file()] if pattern else []


def select(pools, rng, per_type=PER_TYPE, pinned=()):
    """Choose one item per patient, filling each question type up to per_type.

    Already reviewed items in pinned keep their slots and patients, so the
    remaining draws stay one item per patient across the whole cohort.
    """
    pinned = list(pinned)
    quotas = {kind: per_type - sum(1 for item in pinned if item["type"] == kind)
              for kind in TYPES}
    if min(quotas.values()) < 0:
        raise ValueError(f"more reviewed items than the {per_type} per-type target")
    used = {item["patient_key"] for item in pinned}
    general, specific = (set(pools[kind]) - used for kind in TYPES)
    # Limit shared patients assigned to general so each specific quota stays reachable.
    slots = len(specific) - quotas["specific"]
    if slots < 0:
        raise ValueError(f"fewer than {per_type} eligible report-derived patients")
    picked = []
    if quotas["general"]:
        for patient in rng.sample(sorted(general), len(general)):
            if patient in specific:
                if slots == 0:
                    continue
                slots -= 1
            picked.append(patient)
            if len(picked) == quotas["general"]:
                break
    if len(picked) != quotas["general"]:
        raise ValueError(f"fewer than {2 * per_type} distinct patients across the two strata")
    patients = {"general": picked,
                "specific": rng.sample(sorted(specific - set(picked)), quotas["specific"])}
    items = [rng.choice(pools[kind][patient]) for kind in TYPES for patient in patients[kind]]
    items.extend(pinned)
    rng.shuffle(items)
    return items


def question_key(dataset, path, question, answer):
    parts = Path(path).parts
    # The in-house paths can point to the old root or the local exact-series mirror.
    if dataset == "brain_mri_new":
        image_key = parts[-3:]
    else:
        image_key = benchmark.normalize_path(path).parts
    return image_key, question["question"], tuple(sorted(question["choices"].items())), answer


def common_sighted_items(dataset, config_name, kind):
    models = COMPARISON_MODELS if dataset == "brain_mri_new" else MAIN_MODELS
    common = None
    for model in models:
        name = f"{model}_{kind}_{config_name}.json"
        path = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "benchmark_results/standard" / config_name / kind / name
        result = read_json(path)
        scored = {
            question_key(dataset, case["img_path"], q, q["correct_answer"]): q
            for case in result["cases"] for q in case["questions"]
            if q.get("status") == "success" and q.get("is_valid", True)
            and "is_correct" in q and q.get("choices")
        }
        if common is None:
            common = {key: {} for key in scored}
        common = {
            key: {**sources, model: {
                "file": str(path.relative_to(STATE.parent)),
                "question_id": scored[key].get("question_id"),
            }}
            for key, sources in common.items() if key in scored
        }
    return common


def matched_candidates(dataset, config_name):
    pools = candidates(dataset, config_name)
    for kind, pool in pools.items():
        common = common_sighted_items(dataset, config_name, kind)
        for patient in list(pool):
            eligible = []
            for item in pool[patient]:
                key = question_key(dataset, item["path"], item, item["answer"])
                if key in common:
                    item["model_results"] = common[key]
                    eligible.append(item)
            if eligible:
                pool[patient] = eligible
            else:
                del pool[patient]
    return pools

#!/usr/bin/env python3
"""
Convert liver CT VLM benchmark data into the unified JSON format consumed by benchmark_vqa.py.

Reads
-----
  cases.csv
      Columns: "Encrypted Patient MRN", "Encrypted Accession Number"
  liver_ct_qagen_outputs/ct_qagen_{accn}.json
      Per-case QA labels (universal_answers + specific_questions).

Writes
------
  unified_general_ct.json   question_type="general"  (13 universal liver-CT questions)
  unified_specific_ct.json  question_type="specific" (case-specific templated questions)

Image mode is "pil": images are pre-rendered 6×6 PNG grids at
  images/rendered/ct_{accn}/{Phase}_6x6.png
e.g. Arterial_6x6.png, Portal_venous_6x6.png, Delay_6x6.png, Non-contrast_6x6.png
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

# Make sure local imports resolve from this directory
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from liver_ct_qa_payload_generator import generate_case_qa_payload

PROJECT_ROOT = _THIS_DIR.parents[2]
DATASET_ROOT = Path(os.getenv("VQA_DATASETS_DIR", PROJECT_ROOT / "datasets")) / "liver_ct"
CASES_CSV = DATASET_ROOT / "manifests" / "cases.csv"
QAGEN_DIR = (
    Path(os.getenv("VQA_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")) / "dataset_preparation" / "liver_ct"
    / "liver_ct_qagen_outputs"
)
IMAGE_ROOT = DATASET_ROOT / "images" / "rendered"
OUTPUT_GENERAL = DATASET_ROOT / "mcq" / "unified_general_ct.json"
OUTPUT_SPECIFIC = DATASET_ROOT / "mcq" / "unified_specific_ct.json"


def _filter_choices(options: Dict[str, str]) -> Dict[str, str]:
    """Drop empty option slots (C/D/E that were left blank)."""
    return {k: v for k, v in options.items() if v and v.strip()}


def _to_unified_question_general(q: Dict[str, Any]) -> Dict[str, Any]:
    """Map a universal_questions entry from the payload to the unified schema."""
    choices = _filter_choices(q["options"])
    return {
        "field": q["question_id"],          # e.g. "U1_any_lesion"
        "question": q["question"],
        "choices": choices,
        "correct_answer": q["correct_option"],
        "correct_value": q["correct_answer_text"],
        "RequiredImageTypes": q["phases"],  # e.g. ["Portal_venous"]
    }


def _to_unified_question_specific(q: Dict[str, Any]) -> Dict[str, Any]:
    """Map a specific_questions entry from the payload to the unified schema."""
    choices = _filter_choices(q["options"])
    return {
        "field": q.get("template_id", q["question_id"]),  # e.g. "T1_segment_presence"
        "question": q["question"],
        "choices": choices,
        "correct_answer": q["correct_option"],
        "correct_value": q["correct_answer_text"],
        "RequiredImageTypes": q["phases"],
    }


def load_case_pairs(csv_path: Path) -> List[tuple[str, str]]:
    df = pd.read_csv(csv_path)
    pairs = (
        df[["Encrypted Patient MRN", "Encrypted Accession Number"]]
        .dropna()
        .drop_duplicates()
        .values.tolist()
    )
    return [(str(mrn).strip(), str(accn).strip()) for mrn, accn in pairs]


def main() -> None:
    OUTPUT_GENERAL.parent.mkdir(parents=True, exist_ok=True)
    print(f"Reading cases from: {CASES_CSV}")
    pairs = load_case_pairs(CASES_CSV)
    print(f"Found {len(pairs)} unique (MRN, ACCN) pairs")

    general_data: List[Dict[str, Any]] = []
    specific_data: List[Dict[str, Any]] = []
    skipped = 0

    for mrn, accn in pairs:
        try:
            payload = generate_case_qa_payload(
                patient_mrn=mrn,
                ct_accn=accn,
                qagen_dir=QAGEN_DIR,
                image_root=IMAGE_ROOT,
            )
        except FileNotFoundError:
            skipped += 1
            continue
        except Exception as e:
            print(f"  ERROR [{mrn}/{accn}]: {e}")
            skipped += 1
            continue

        img_path = payload["exam_image_dir"]

        # ── General (universal) entry ──────────────────────────────────────
        general_questions = [
            _to_unified_question_general(q)
            for q in payload["universal_questions"]
            if q.get("correct_option")          # skip questions with no labeled answer
        ]
        if general_questions:
            general_data.append({
                "img_path": img_path,
                "mode": "pil",
                "questions": general_questions,
            })

        # ── Specific entry ─────────────────────────────────────────────────
        specific_questions = [
            _to_unified_question_specific(q)
            for q in payload["specific_questions"]
            if q.get("correct_option")
        ]
        if specific_questions:
            specific_data.append({
                "img_path": img_path,
                "mode": "pil",
                "questions": specific_questions,
            })

    print(f"Skipped (missing qagen): {skipped}")
    print(f"General entries: {len(general_data)}  "
          f"({sum(len(c['questions']) for c in general_data)} questions)")
    print(f"Specific entries: {len(specific_data)}  "
          f"({sum(len(c['questions']) for c in specific_data)} questions)")

    OUTPUT_GENERAL.write_text(
        json.dumps({"question_type": "general", "data": general_data},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved -> {OUTPUT_GENERAL}")

    OUTPUT_SPECIFIC.write_text(
        json.dumps({"question_type": "specific", "data": specific_data},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved -> {OUTPUT_SPECIFIC}")


if __name__ == "__main__":
    main()

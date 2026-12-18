#!/usr/bin/env python3
"""
Convert liver MRI VLM benchmark data into the unified JSON format consumed by benchmark_vqa.py.

Reads
-----
  liver_mri_qagen_outputs/mri_qagen_{accn}.json
      Per-case QA labels (universal_answers + specific_questions).
  images/rendered/{accn}/{phase}/00.png .. 35.png

Writes
------
  <output_dir>/unified_general_mri.json   question_type="general"
  <output_dir>/unified_specific_mri.json  question_type="specific"

Image mode is "pil": images are pre-rendered PNG slices at
  images/rendered/<accn>/<phase>/00.png .. 35.png
"""

from __future__ import annotations

import os
import json
import re
from pathlib import Path
from typing import Any, Dict, List

CODE_ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = Path(os.getenv("VQA_DATASETS_DIR", CODE_ROOT / "datasets")) / "liver_mri"
PROJECT_ROOT = CODE_ROOT
QAGEN_DIR = (
    Path(os.getenv("VQA_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")) / "dataset_preparation" / "liver_mri"
    / "liver_mri_qagen_outputs"
)
IMAGE_ROOT = DATASET_ROOT / "images" / "rendered"
OUTPUT_DIR = DATASET_ROOT / "mcq"
OUTPUT_GENERAL = OUTPUT_DIR / "unified_general_mri.json"
OUTPUT_SPECIFIC = OUTPUT_DIR / "unified_specific_mri.json"

MRI_UNIVERSAL_QUESTION_SPECS = [
    {"id": "U1_any_lesion", "question": "Is there any focal hepatic lesion in the liver?",
     "options": ["Yes", "No"]},
    {"id": "U2_multifocality", "question": "How many discrete hepatic lesions are present?",
     "options": ["None", "Single", "Multiple", "Diffuse/innumerable"]},
    {"id": "U3_largest_size_bucket", "question": "What is the approximate size of the largest hepatic lesion?",
     "options": ["<1 cm", "1–2 cm", "2–5 cm", ">5 cm", "No lesion"]},
    {"id": "U4_contrast_agent_class", "question": "What class of gadolinium contrast agent was used?",
     "options": ["Hepatobiliary (e.g., gadoxetate, gadobenate)", "Extracellular (e.g., gadobutrol)", "Unknown"]},
    {"id": "U5_any_aphe", "question": "Does any hepatic lesion demonstrate non-rim arterial phase hyperenhancement (APHE)?",
     "options": ["Yes", "No", "No lesion"]},
    {"id": "U6_any_washout_PVP", "question": "Does any hepatic lesion demonstrate washout appearance in the portal venous phase?",
     "options": ["Yes", "No", "No lesion", "Unknown"]},
    {"id": "U7_any_capsule", "question": "Is an enhancing capsule/pseudocapsule visible around any lesion?",
     "options": ["Yes", "No", "No lesion", "Unknown"]},
    {"id": "U8_any_T2_hyper", "question": "What is the T2 signal intensity of the largest lesion relative to liver?",
     "options": ["Mild–moderate T2 hyperintensity", "Marked (fluid-like) T2 hyperintensity", "None", "No lesion", "Unknown"]},
    {"id": "U9_any_restricted_diffusion", "question": "Does any hepatic lesion demonstrate restricted diffusion on DWI?",
     "options": ["Yes", "No", "No lesion", "Indeterminate", "Unknown"]},
    {"id": "U10_any_HBP_hypo", "question": "Does any hepatic lesion demonstrate hypointensity on the hepatobiliary phase (HBP)?",
     "options": ["Yes", "No", "No lesion", "HBP not performed", "Unknown"]},
    {"id": "U11_any_intralesional_fat", "question": "Is there intralesional fat (signal drop on out-of-phase)?",
     "options": ["Yes", "No lesion", "Indeterminate", "Unknown"]},
    {"id": "U12_any_blood_products", "question": "Is there intralesional T1 hyperintensity suggesting blood products?",
     "options": ["Yes", "No", "No lesion", "Unknown"]},
    {"id": "U13_macrovascular_invasion", "question": "Is there imaging evidence of tumor-in-vein (macrovascular invasion)?",
     "options": ["Yes", "No", "Indeterminate", "Unknown"]},
    {"id": "U14_portal_vein_status", "question": "What is the status of the portal vein?",
     "options": ["Patent", "Occluded (bland thrombus)", "Tumor thrombus suspected", "Indeterminate", "Unknown"]},
    {"id": "U15_biliary_dilation", "question": "Is there intrahepatic biliary ductal dilatation?",
     "options": ["Yes", "No", "Unknown"]},
    {"id": "U16_cirrhosis", "question": "Does the liver demonstrate cirrhotic morphology (nodular contour / volume redistribution)?",
     "options": ["Yes", "No", "Indeterminate", "Unknown"]},
    {"id": "U17_ascites", "question": "Is ascites present?",
     "options": ["Yes", "No", "Unknown"]},
    {"id": "U18_extrahepatic_spread_abdomen", "question": "Is there MRI evidence of extrahepatic spread in the abdomen?",
     "options": ["Yes", "No", "Unknown"]},
    {"id": "U19_ln_metastasis", "question": "Are there enlarged abdominal lymph nodes suspicious for metastases?",
     "options": ["Yes", "No", "Unknown"]},
    {"id": "U20_liver_iron_or_steatosis", "question": "Is there evidence of hepatic iron overload or steatosis on chemical-shift imaging?",
     "options": ["Iron overload (signal drop on in-phase / long-TE)", "Steatosis (signal drop on out-of-phase)", "Neither", "Indeterminate", "Unknown"]},
]

OPTION_LETTERS = ("A", "B", "C", "D", "E")


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _build_options_from_list(options: list[str]) -> dict[str, str]:
    out = {}
    for i, opt in enumerate(options[:len(OPTION_LETTERS)]):
        out[OPTION_LETTERS[i]] = str(opt)
    return out


def _match_answer_to_option(answer_text: str, options: dict[str, str]) -> str:
    answer_norm = _normalize_text(answer_text)
    if not answer_norm:
        return ""
    for key, value in options.items():
        if answer_norm == _normalize_text(value):
            return key
    if answer_norm in {"unknown", "indeterminate"}:
        for key, value in options.items():
            if _normalize_text(value) in {"unknown", "indeterminate"}:
                return key
    return ""


def _filter_choices(options: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in options.items() if v and v.strip()}


def convert_universal_to_general(universal_answers: dict, accession: str) -> list[dict]:
    questions = []
    for spec in MRI_UNIVERSAL_QUESTION_SPECS:
        qid = spec["id"]
        entry = universal_answers.get(qid, {})
        if not entry:
            continue
        answer_text = str(entry.get("answer", "")).strip()
        phase_codes = entry.get("phase", [])
        if not answer_text or answer_text.lower() == "unknown":
            continue

        options = _build_options_from_list(spec["options"])
        correct_option = _match_answer_to_option(answer_text, options)
        if not correct_option:
            continue

        questions.append({
            "field": qid,
            "question": spec["question"],
            "choices": _filter_choices(options),
            "correct_answer": correct_option,
            "correct_value": options.get(correct_option, answer_text),
            "RequiredImageTypes": phase_codes,
        })
    return questions


def convert_specific_questions(specific_questions: list[dict]) -> list[dict]:
    questions = []
    for q in specific_questions:
        options_raw = q.get("options", {})
        correct_option = str(q.get("correct_option", "")).strip().upper()
        if not correct_option or correct_option not in OPTION_LETTERS:
            continue

        choices = _filter_choices(options_raw)
        if not choices:
            continue

        correct_value = options_raw.get(correct_option, "")
        phase_codes = q.get("phase", [])

        questions.append({
            "field": q.get("template_id", ""),
            "question": q.get("question", ""),
            "choices": choices,
            "correct_answer": correct_option,
            "correct_value": correct_value,
            "RequiredImageTypes": phase_codes,
        })
    return questions


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    qagen_files = sorted(QAGEN_DIR.glob("mri_qagen_*.json"))
    print(f"Found {len(qagen_files)} MRI QA gen files")

    general_data: List[Dict[str, Any]] = []
    specific_data: List[Dict[str, Any]] = []
    skipped = 0

    for qf in qagen_files:
        try:
            with open(qf, "r", encoding="utf-8") as f:
                case_data = json.load(f)
        except Exception as e:
            print(f"  ERROR reading {qf.name}: {e}")
            skipped += 1
            continue

        accession = case_data.get("accession", qf.stem.replace("mri_qagen_", ""))
        img_path = str(IMAGE_ROOT / accession)

        universal_answers = case_data.get("universal_answers", {}) or {}
        general_questions = convert_universal_to_general(universal_answers, accession)
        if general_questions:
            general_data.append({
                "img_path": img_path,
                "mode": "pil",
                "questions": general_questions,
            })

        specific_questions_raw = case_data.get("specific_questions", []) or []
        specific_questions = convert_specific_questions(specific_questions_raw)
        if specific_questions:
            specific_data.append({
                "img_path": img_path,
                "mode": "pil",
                "questions": specific_questions,
            })

    print(f"Skipped: {skipped}")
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

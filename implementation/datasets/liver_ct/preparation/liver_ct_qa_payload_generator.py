#!/usr/bin/env python3
"""
Build per-case CT liver VLM payloads from existing QA labels + saved phase grid images.
"""

from __future__ import annotations

import os
import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

try:
    from conversation_prompts_liver_ct import (
        CASE_SPECIFIC_TEMPLATES,
        UNIVERSAL_QUESTION_SPECS,
    )
except ModuleNotFoundError:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from conversation_prompts_liver_ct import (
        CASE_SPECIFIC_TEMPLATES,
        UNIVERSAL_QUESTION_SPECS,
    )

CODE_ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = Path(os.getenv("VQA_DATASETS_DIR", CODE_ROOT / "datasets")) / "liver_ct"
PROJECT_ROOT = CODE_ROOT
DEFAULT_QAGEN_DIR = (
    Path(os.getenv("VQA_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")) / "dataset_preparation" / "liver_ct"
    / "liver_ct_qagen_outputs"
)
DEFAULT_IMAGE_ROOT = DATASET_ROOT / "images" / "rendered"

OPTION_LETTERS = ("A", "B", "C", "D", "E")
PHASE_CODE_TO_NAME = {
    "AP": "Arterial",
    "PVP": "Portal_venous",
    "DP": "Delay",
}


def _dedupe_keep_order(values: Sequence[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for v in values:
        if v not in seen:
            out.append(v)
            seen.add(v)
    return out


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _canonical_phase_name(phase_name: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", "_", phase_name.strip().lower()).strip("_")
    if norm in {"ap", "art", "arterial", "arterial_phase"}:
        return "Arterial"
    if norm in {"pvp", "portal_venous", "portalvenous", "portal", "venous"}:
        return "Portal_venous"
    if norm in {"dp", "delay", "delayed", "delayed_phase"}:
        return "Delay"
    if norm in {"non_contrast", "noncontrast", "nc"}:
        return "Non-contrast"
    if norm in {"other"}:
        return "Other"
    return phase_name


def _build_options_from_list(options: Sequence[str]) -> Dict[str, str]:
    out = {k: "" for k in OPTION_LETTERS}
    for i, option_text in enumerate(options[: len(OPTION_LETTERS)]):
        out[OPTION_LETTERS[i]] = str(option_text)
    return out


def _normalize_options_dict(options: Mapping[str, Any]) -> Dict[str, str]:
    out = {k: "" for k in OPTION_LETTERS}
    for key in OPTION_LETTERS:
        val = options.get(key, "")
        out[key] = "" if val is None else str(val)
    return out


def _match_answer_to_option(answer_text: str, options: Mapping[str, str]) -> str:
    answer_norm = _normalize_text(answer_text)
    if not answer_norm:
        return ""

    for key, value in options.items():
        if answer_norm == _normalize_text(value):
            return key

    # Conservative fallback for ambiguous labels.
    if answer_norm in {"unknown", "indeterminate"}:
        for key, value in options.items():
            if _normalize_text(value) in {"unknown", "indeterminate"}:
                return key

    return ""


def _phase_codes_to_names(phase_codes: Sequence[str]) -> List[str]:
    names = [PHASE_CODE_TO_NAME.get(str(code), str(code)) for code in phase_codes]
    return _dedupe_keep_order(names)


def _load_case_qagen(ct_accn: str, qagen_dir: Path) -> Tuple[Dict[str, Any], Path]:
    qagen_path = qagen_dir / f"ct_qagen_{ct_accn}.json"
    if not qagen_path.exists():
        raise FileNotFoundError(f"QAGEN file not found: {qagen_path}")
    with open(qagen_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data, qagen_path


def _collect_phase_images(patient_mrn: str, ct_accn: str, image_root: Path) -> Tuple[Dict[str, str], Path]:
    # The canonical rendered layout is case-first; patient identity is kept in
    # manifests rather than duplicated in the filesystem hierarchy.
    exam_dir = image_root / f"ct_{ct_accn}"
    phase_images: Dict[str, str] = {}
    if not exam_dir.exists():
        return phase_images, exam_dir

    for png in sorted(exam_dir.glob("*_6x6.png")):
        phase_raw = png.name[: -len("_6x6.png")]
        phase_images[_canonical_phase_name(phase_raw)] = str(png.resolve())
    return phase_images, exam_dir


def _phase_images_for_codes(
    phase_codes: Sequence[str], available_phase_images: Mapping[str, str]
) -> Tuple[List[str], List[str], List[str]]:
    phases = _phase_codes_to_names(phase_codes)
    images = [available_phase_images[p] for p in phases if p in available_phase_images]
    missing = [p for p in phases if p not in available_phase_images]
    return phases, images, missing


def _template_phase_lookup() -> Dict[str, List[str]]:
    lookup: Dict[str, List[str]] = {}
    for template in CASE_SPECIFIC_TEMPLATES:
        template_id = str(template.get("template_id", ""))
        lookup[template_id] = [str(x) for x in template.get("phase", [])]
    return lookup


def _specific_phase_codes(
    template_id: str,
    question_text: str,
    template_phase_lookup: Mapping[str, Sequence[str]],
) -> Tuple[List[str], str]:
    q = question_text.lower()

    # User-specified override rules for specific questions.
    if re.search(r"\bwashout\b|\bcapsule\b|\bpseudocapsule\b", q):
        return ["PVP", "DP"], "keyword_washout_capsule"
    if re.search(r"\baphe\b|arterial phase hyperenhancement|\barterial\b", q):
        return ["AP"], "keyword_aphe_arterial"

    if template_id in template_phase_lookup and template_phase_lookup[template_id]:
        return [str(x) for x in template_phase_lookup[template_id]], "template_default"

    return ["PVP"], "fallback_portal_venous"


def generate_case_qa_payload(
    patient_mrn: str,
    ct_accn: str,
    qagen_dir: Path | str = DEFAULT_QAGEN_DIR,
    image_root: Path | str = DEFAULT_IMAGE_ROOT,
) -> Dict[str, Any]:
    """
    Return one dict with universal + specific questions and required phase images.

    Output fields per question include:
    - question
    - images (paths to feed to VLM)
    - options (A-E)
    - correct_option
    - correct_answer_text
    """
    patient_mrn = str(patient_mrn).strip()
    ct_accn = str(ct_accn).strip()
    if not patient_mrn or not ct_accn:
        raise ValueError("patient_mrn and ct_accn are required.")

    qagen_dir = Path(qagen_dir)
    image_root = Path(image_root)

    case_data, qagen_path = _load_case_qagen(ct_accn=ct_accn, qagen_dir=qagen_dir)
    phase_images, exam_dir = _collect_phase_images(
        patient_mrn=patient_mrn, ct_accn=ct_accn, image_root=image_root
    )
    template_lookup = _template_phase_lookup()

    out: Dict[str, Any] = {
        "patient_mrn": patient_mrn,
        "ct_accn": ct_accn,
        "qagen_json": str(qagen_path.resolve()),
        "exam_image_dir": str(exam_dir.resolve()),
        "available_phase_images": phase_images,
        "universal_questions": [],
        "specific_questions": [],
    }

    universal_answers = case_data.get("universal_answers", {}) or {}
    for spec in UNIVERSAL_QUESTION_SPECS:
        qid = str(spec["id"])
        question = str(spec["question"])
        phase_codes = [str(x) for x in spec.get("phase", [])]
        phases, images, missing_phases = _phase_images_for_codes(
            phase_codes=phase_codes,
            available_phase_images=phase_images,
        )

        options = _build_options_from_list(spec.get("options", []))
        answer_text = str((universal_answers.get(qid, {}) or {}).get("answer", "")).strip()
        correct_option = _match_answer_to_option(answer_text=answer_text, options=options)

        out["universal_questions"].append(
            {
                "question_id": qid,
                "question_type": "universal",
                "question": question,
                "phase_codes": phase_codes,
                "phases": phases,
                "images": images,
                "missing_phases": missing_phases,
                "options": options,
                "correct_option": correct_option,
                "correct_answer_text": options.get(correct_option, answer_text),
                "raw_answer_text": answer_text,
            }
        )

    specific_questions = case_data.get("specific_questions", []) or []
    for idx, row in enumerate(specific_questions, start=1):
        template_id = str(row.get("template_id", "")).strip()
        question = str(row.get("question", "")).strip()

        phase_codes, phase_rule = _specific_phase_codes(
            template_id=template_id,
            question_text=question,
            template_phase_lookup=template_lookup,
        )
        phases, images, missing_phases = _phase_images_for_codes(
            phase_codes=phase_codes,
            available_phase_images=phase_images,
        )

        options = _normalize_options_dict(row.get("options", {}))
        correct_option = str(row.get("correct_option", "")).strip().upper()
        if correct_option not in OPTION_LETTERS:
            correct_option = ""

        out["specific_questions"].append(
            {
                "question_id": f"S{idx:02d}",
                "template_id": template_id,
                "question_type": "specific",
                "question": question,
                "phase_codes": phase_codes,
                "phases": phases,
                "phase_selection_rule": phase_rule,
                "images": images,
                "missing_phases": missing_phases,
                "options": options,
                "correct_option": correct_option,
                "correct_answer_text": options.get(correct_option, ""),
            }
        )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate one CT liver VLM QA payload dict from MRN + ACCN "
            "using existing qagen outputs and phase-grid images."
        )
    )
    parser.add_argument("--mrn", required=True, help="Encrypted Patient MRN")
    parser.add_argument("--accn", required=True, help="Encrypted CT Accession Number")
    parser.add_argument(
        "--qagen-dir",
        default=str(DEFAULT_QAGEN_DIR),
        help="Directory containing ct_qagen_<accn>.json files",
    )
    parser.add_argument(
        "--image-root",
        default=str(DEFAULT_IMAGE_ROOT),
        help="Root directory containing ct_<accn> rendered case folders",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON pretty-print indent (set 0 for compact output)",
    )
    args = parser.parse_args()

    payload = generate_case_qa_payload(
        patient_mrn=args.mrn,
        ct_accn=args.accn,
        qagen_dir=args.qagen_dir,
        image_root=args.image_root,
    )
    indent = None if args.indent <= 0 else args.indent
    print(json.dumps(payload, ensure_ascii=False, indent=indent))


if __name__ == "__main__":
    main()

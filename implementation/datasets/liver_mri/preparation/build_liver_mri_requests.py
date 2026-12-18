"""Build liver MRI requests locally with the archived prompts (Python 3.10+).

    python build_liver_mri_requests.py cases.csv > requests.jsonl

Use de-identified data only. Each CSV row describes one lesion. Repeat the
same Findings and Impression for all rows of one Encrypted Accession Number.
The output includes report text and IDs. Keep it private. No API is called.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from conversation_prompts_liver_mri import (
    SYSTEM_PROMPT,
    UNIVERSAL_QUESTION_SPECS,
    CASE_SPECIFIC_TEMPLATES,
    USER_INSTRUCTIONS,
)

ID = "Encrypted Accession Number"
CONFIG = {
    "max_lesion_rows_passed": 50,
    "max_segments_per_case": 3,
    "max_specific_questions_total": 12,
}

SECTION_HEADER_RE = re.compile(
    r"^(?P<header>[A-Z][A-Za-z /_-]{1,40}):",
    re.MULTILINE
)

def extract_liver_section(findings_text: str) -> str:
    """Extract ONLY the content under 'Liver:' until the next section header."""
    if not findings_text:
        return ""
    text = findings_text.strip()
    liver_match = re.search(r"^Liver:\s*", text, flags=re.MULTILINE)
    if not liver_match:
        return ""
    start = liver_match.end()
    next_header = SECTION_HEADER_RE.search(text, start)
    end = next_header.start() if next_header else len(text)
    return text[start:end].strip()

# ==========================
# Contrast agent classifier
# ==========================
# Gadoxetate (Eovist/Primovist) and gadobenate (MultiHance) have hepatobiliary
# uptake and enable HBP/TP — LI-RADS v2018 washout must be scored on PVP only.
# Extracellular agents: gadobutrol (Gadavist), gadoterate (Dotarem/Clariscan),
# gadopentetate (Magnevist), gadodiamide (Omniscan), gadoversetamide (OptiMARK).
HBP_AGENT_TOKENS = [
    r"\beovist\b", r"\bgadoxetat\w*\b", r"\bprimovist\b",
    r"\bmultihance\b", r"\bgadobenat\w*\b",
]
EXTRACELLULAR_AGENT_TOKENS = [
    r"\bgadavist\b", r"\bgadobutr\w*\b",
    r"\bdotarem\b", r"\bgadoterat\w*\b", r"\bclariscan\b",
    r"\bmagnevist\b", r"\bgadopentet\w*\b",
    r"\bomniscan\b", r"\bgadodiamid\w*\b",
    r"\boptimark\b", r"\bgadoversetamid\w*\b",
]

def classify_contrast_agent(*texts: str) -> str:
    blob = " ".join(t for t in texts if t).lower()
    for pat in HBP_AGENT_TOKENS:
        if re.search(pat, blob):
            return "hepatobiliary"
    for pat in EXTRACELLULAR_AGENT_TOKENS:
        if re.search(pat, blob):
            return "extracellular"
    # Heuristic fallback — explicit mention of an HBP-only phase implies HBP agent.
    if re.search(r"\bhepatobiliary phase\b|\b20[- ]?min(ute)? delayed\b|\btransitional phase\b", blob):
        return "hepatobiliary"
    return "unknown"


def norm(value: str | None) -> str:
    return value or ""


def row_to_lesion_obj(row: Dict[str, Any]) -> Dict[str, Any]:
    """Keep MRI-relevant per-lesion fields if present in the CSV.

    Includes CT-equivalent fields (size, location, APHE, washout, capsule,
    change_in_size, treatment_applied) plus MRI-specific fields (T2 signal,
    DWI restriction, HBP signal, TP signal, chemical-shift fat, blood
    products). Missing columns are silently skipped so this works on either a
    full MRI extraction schema or the legacy CT-style schema.
    """
    keep = [
        # shared
        "lesion_id", "size", "location",
        "arterial_hyperenhancement", "washout", "capsule",
        "change_in_size", "treatment_applied", "notes",
        # MRI-specific
        "t2_signal", "dwi_restriction", "adc_value",
        "hbp_signal", "tp_signal",
        "chemical_shift_fat", "intralesional_blood_products",
        "peripheral_nodular_enhancement", "central_scar",
        "mosaic_architecture", "nodule_in_nodule", "corona_enhancement",
    ]
    out = {}
    for k in keep:
        if k in row:
            v = norm(row[k]).strip()
            if v and v.upper() != "NOT SPECIFIED":
                out[k] = v
    return out

# ==========================
# JSON Schema (recommended)
# ==========================
def build_response_format() -> Dict[str, Any]:
    phase_array_schema = {"type": "array", "items": {"type": "string"}, "minItems": 1}
    universal_props = {
        spec["id"]: {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "phase": phase_array_schema,
            },
            "required": ["answer", "phase"],
            "additionalProperties": False,
        }
        for spec in UNIVERSAL_QUESTION_SPECS
    }

    schema = {
        "type": "object",
        "required": ["accession", "universal_answers", "specific_questions"],
        "properties": {
            "accession": {"type": "string"},
            "universal_answers": {
                "type": "object",
                "properties": universal_props,
                "required": [spec["id"] for spec in UNIVERSAL_QUESTION_SPECS],
                "additionalProperties": False,
            },
            "specific_questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "template_id": {"type": "string"},
                        "question": {"type": "string"},
                        "phase": phase_array_schema,
                        "options": {
                            "type": "object",
                            "properties": {
                                "A": {"type": "string"},
                                "B": {"type": "string"},
                                "C": {"type": "string"},
                                "D": {"type": "string"},
                                "E": {"type": "string"},
                            },
                            "required": ["A", "B", "C", "D", "E"],
                            "additionalProperties": False,
                        },
                        "correct_option": {"type": "string"},
                    },
                    "required": ["template_id", "question", "phase", "options", "correct_option"],
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "liver_mri_qagen",
            "schema": schema,
            "strict": True,
        },
    }


def build_request(
    accession: str,
    liver_findings: str,
    impression: str,
    lesion_rows: List[Dict[str, Any]],
    contrast_agent_class: str,
) -> Dict[str, Any]:

    payload = {
        "accession": accession,
        "report_text": {
            "findings": liver_findings,
            "impression": impression,
        },
        "lesion_rows": lesion_rows[: CONFIG["max_lesion_rows_passed"]],
        "contrast_agent_class": contrast_agent_class,
        "universal_question_specs": UNIVERSAL_QUESTION_SPECS,
        "template_library": CASE_SPECIFIC_TEMPLATES,
        "instantiation_policy": {
            "max_segments_per_case": CONFIG["max_segments_per_case"],
            "max_specific_questions_total": CONFIG["max_specific_questions_total"],
            "hbp_tp_gating_rule": (
                "Only instantiate T8_segment_HBP_signal / T9_segment_TP_signal "
                "when contrast_agent_class == 'hepatobiliary'. Otherwise skip."
            ),
        },
        "instructions": USER_INSTRUCTIONS,
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "response_format": build_response_format(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    cases = {}
    with args.csv_path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {ID, "Findings", "Impression"}.issubset(rows.fieldnames or []):
            parser.error(f"Required columns are {ID}, Findings and Impression")
        for row in rows:
            acc = (row[ID] or "").strip()
            if not acc:
                parser.error(f"Missing accession at line {rows.line_num}")
            report = (row["Findings"] or "", row["Impression"] or "")
            previous, lesions = cases.setdefault(acc, (report, []))
            if previous != report:
                parser.error(f"Conflicting reports at line {rows.line_num}")
            lesions.append(row_to_lesion_obj(row))

    for acc, ((findings, impression), lesions) in sorted(cases.items()):
        request = build_request(
            acc, extract_liver_section(findings), impression, lesions,
            classify_contrast_agent(findings, impression),
        )
        print(json.dumps(request, ensure_ascii=False))


if __name__ == "__main__":
    main()

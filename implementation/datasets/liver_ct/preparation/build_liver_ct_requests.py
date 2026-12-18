#!/usr/bin/env python3
"""
Run CT liver question generation using structured 'Liver:' findings only.

Pipeline:
- CSV -> group by accession
- Extract ONLY Liver: section from Findings
- Call Azure OpenAI Chat Completions
- Generate:
    (1) universal CT liver answers
    (2) case-specific CT questions
- Save per-accession JSON + summary CSV

REQUIRES:
- conversation_prompts_liver_ct.py in the same directory
- AZURE_API_KEY env var set (launcher script exports it from your chosen
  system variable, e.g. AZURE_API_KEY)
"""

import os
import re
import json
import time
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
from openai import AzureOpenAI

from conversation_prompts_liver_ct import (
    SYSTEM_PROMPT,
    UNIVERSAL_QUESTION_SPECS,
    CASE_SPECIFIC_TEMPLATES,
    USER_INSTRUCTIONS,
)

# ==========================
# API CONFIG
# ==========================
API_VERSION = "2025-04-01-preview"
RESOURCE_ENDPOINT = os.environ["AZURE_OPENAI_ENDPOINT"]
CHAT_MODEL = os.environ["AZURE_OPENAI_DEPLOYMENT"]  # must match deployment name

API_KEY = os.getenv("AZURE_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "AZURE_API_KEY is not set. Export it from your chosen system "
        "variable (e.g. AZURE_API_KEY) before running."
    )

client = AzureOpenAI(
    api_key=API_KEY,
    api_version=API_VERSION,
    azure_endpoint=RESOURCE_ENDPOINT,
)

# ==========================
# RUN CONFIG
# ==========================
CODE_ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = Path(os.getenv("VQA_DATASETS_DIR", CODE_ROOT / "datasets")) / "liver_ct"
PROJECT_ROOT = CODE_ROOT
QAGEN_ROOT = Path(os.getenv("VQA_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")) / "dataset_preparation" / "liver_ct"

CONFIG = {
    "csv_path": str(DATASET_ROOT / "manifests" / "cases.csv"),

    # CSV columns
    "findings_col": "Findings",
    "impression_col": "Impression",
    "accession_col": "Encrypted Accession Number",

    # Output
    "output_dir": str(QAGEN_ROOT / "liver_ct_qagen_outputs"),
    "summary_csv": str(QAGEN_ROOT / "liver_ct_qagen_summary.csv"),

    # Limits
    "max_lesion_rows_passed": 50,
    "max_segments_per_case": 3,
    "max_specific_questions_total": 10,

    # Retry policy
    "max_retries_per_doc": 3,
    "base_backoff_seconds": 15,

    # Schema enforcement
    "use_json_schema": True,
}

# ==========================
# STRICT Liver: extractor
# ==========================
SECTION_HEADER_RE = re.compile(
    r"^(?P<header>[A-Z][A-Za-z /_-]{1,40}):",
    re.MULTILINE
)

def extract_liver_section(findings_text: str) -> str:
    """
    Extract ONLY the content under 'Liver:' until the next section header.
    Returns empty string if Liver: not found.
    """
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
# Utils
# ==========================
def norm(x) -> str:
    if pd.isna(x):
        return ""
    return str(x)

def sanitize_filename(s: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", str(s))
    return s[:120]

def row_to_lesion_obj(row: Dict[str, Any]) -> Dict[str, Any]:
    keep = [
        "lesion_id",
        "size",
        "location",
        "arterial_hyperenhancement",
        "washout",
        "capsule",
        "change_in_size",
        "treatment_applied",
        "notes",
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
    universal_props = {
        spec["id"]: {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
            },
            "required": ["answer"],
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
                    "required": ["template_id", "question", "options", "correct_option"],
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "liver_ct_qagen",
            "schema": schema,
            "strict": True,
        },
    }

# ==========================
# LLM call with retries
# ==========================
def call_model(
    accession: str,
    liver_findings: str,
    impression: str,
    lesion_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:

    payload = {
        "accession": accession,
        "report_text": {
            "findings": liver_findings,
            "impression": impression,
        },
        "lesion_rows": lesion_rows[: CONFIG["max_lesion_rows_passed"]],
        "universal_question_specs": UNIVERSAL_QUESTION_SPECS,
        "template_library": CASE_SPECIFIC_TEMPLATES,
        "instantiation_policy": {
            "max_segments_per_case": CONFIG["max_segments_per_case"],
            "max_specific_questions_total": CONFIG["max_specific_questions_total"],
        },
        "instructions": USER_INSTRUCTIONS,
    }

    response_format = build_response_format() if CONFIG["use_json_schema"] else None

    last_error = None
    for attempt in range(CONFIG["max_retries_per_doc"]):
        try:
            kwargs = dict(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            )
            if response_format:
                kwargs["response_format"] = response_format

            resp = client.chat.completions.create(**kwargs)
            return json.loads(resp.choices[0].message.content)

        except Exception as e:
            last_error = e
            wait = CONFIG["base_backoff_seconds"] * (attempt + 1)
            print(f"[{accession}] Retry {attempt+1}: {e} — sleeping {wait}s")
            time.sleep(wait)

    raise RuntimeError(f"{accession} failed: {last_error}")

# ==========================
# MAIN
# ==========================
def main():
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    Path(CONFIG["summary_csv"]).parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CONFIG["csv_path"])
    df["_acc"] = df[CONFIG["accession_col"]].astype(str)

    summary_rows = []

    for acc, sub in df.groupby("_acc"):
        raw_findings = norm(sub[CONFIG["findings_col"]].iloc[0])
        liver_findings = extract_liver_section(raw_findings)

        raw_impression = norm(sub[CONFIG["impression_col"]].iloc[0])

        lesion_rows = [row_to_lesion_obj(r) for _, r in sub.iterrows()]

        print("Preparing examination")

        try:
            out = call_model(
                accession=acc,
                liver_findings=liver_findings,
                impression=raw_impression,
                lesion_rows=lesion_rows,
            )
        except Exception as e:
            print("Generation failed", type(e).__name__)
            continue

        safe_acc = sanitize_filename(acc)
        out_path = os.path.join(CONFIG["output_dir"], f"ct_qagen_{safe_acc}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

        row_sum = {"accession": acc}
        ua = out.get("universal_answers", {})
        for spec in UNIVERSAL_QUESTION_SPECS:
            row_sum[spec["id"]] = (ua.get(spec["id"], {}) or {}).get("answer", "")
        row_sum["n_specific_questions"] = len(out.get("specific_questions", []))
        summary_rows.append(row_sum)

    pd.DataFrame(summary_rows).to_csv(CONFIG["summary_csv"], index=False)
    print("\nDONE")
    print("Outputs:", CONFIG["output_dir"])
    print("Summary:", CONFIG["summary_csv"])

if __name__ == "__main__":
    main()

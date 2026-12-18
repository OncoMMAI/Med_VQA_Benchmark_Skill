"""Pilot ordinal answerability risk on scored benchmark items."""

import os
import argparse
import csv
import json
import sqlite3
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from revision_filter_full import MODEL, ROOT, section
from run_filter_pilot import inventory

STATE = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "radiologist_review"
OUTPUT = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "revision_filter_risk_pilot"
PROMPT = (ROOT / "paper/prompts/revision_llm_risk_prompt.md").read_text()
LIVER_MRI_PROMPT = (ROOT / "paper/prompts/revision_llm_risk_liver_mri_prompt.md").read_text()
COHORT_PROMPTS = {
    "liver_ct": (PROMPT, ("Liver CT prompt rules",)),
    "liver_mri": (LIVER_MRI_PROMPT, ("Liver MRI prompt rules",)),
    "lung_ct": (PROMPT, ("Lung CT prompt rules",)),
    "pdgm_new": (PROMPT, ("Brain MRI prompt rules", "Public PDGM risk delivery notes")),
    "brain_mri_new": (PROMPT, ("Brain MRI prompt rules", "In-house Brain MRI risk delivery notes")),
    "pancreas_ct": (PROMPT, ("Pancreas CT prompt rules",)),
}

FIXED_CHECKLIST = """Use the image inventory to distinguish a confirmed missing input from an
unverified one. An explicit comparison with a prior study requires evidence
from that study; a date in the question provides no comparison evidence. When
a question only asks about the current scan, decide whether its actual options
require any comparison. A finding's visibility is unknown when only metadata
is available. Treat that uncertainty as ordinary unless it combines with an
item-specific concern. The mode of the examination and the required field in
the question do not establish which image series was delivered. The reference
key indicates the intended response and is not independent proof of an image
finding. Output the integer risk alone in the specified JSON object."""

SCHEMA = {
    "type": "object",
    "properties": {"risk": {"type": "integer", "enum": [0, 1, 2, 3, 4]}},
    "required": ["risk"],
    "additionalProperties": False,
}


def risk_prompt(dataset):
    prompt, sections = COHORT_PROMPTS[dataset]
    system = (prompt + "\n\nUse the following imaging-specific rules to identify concrete risk factors. "
              "Translate any keep, exclude, or review guidance in those rules into the numeric risk scale above."
              "\n\n" + "\n\n".join(section(title) for title in sections))
    if dataset in {"liver_ct", "lung_ct"}:
        system += "\n\n" + FIXED_CHECKLIST
    return system


def infer_risk(system, text):
    payload = {
        "model": MODEL,
        "temperature": 0,
        "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answerability_risk", "strict": True, "schema": SCHEMA},
        },
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
    }
    request = urllib.request.Request(
        os.getenv("VQA_SCREEN_URL", "http://127.0.0.1:8015/v1/chat/completions"),
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    for _ in range(3):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                message = json.load(response)["choices"][0]["message"]["content"]
            risk = json.loads(message)["risk"]
            if type(risk) is int and 0 <= risk <= 4:
                return risk
        except (OSError, ValueError, KeyError, TypeError):
            continue
    raise RuntimeError("No valid risk score")


def classify(item):
    inputs = {
        "question": item["question"],
        "choices": item["choices"],
        "reference_key": item["answer"],
        "question_type": item["type"],
        "delivered_input_inventory": inventory(item),
    }
    return item["id"], infer_risk(risk_prompt(item["dataset"]), json.dumps(inputs, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "risk_scores_by_cohort.csv")
    parser.add_argument("--dataset", action="append", choices=COHORT_PROMPTS)
    args = parser.parse_args()
    items = json.loads((STATE / "panel.json").read_text())["items"]
    with sqlite3.connect((STATE / "review.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        rated = {r[0] for r in db.execute("""SELECT DISTINCT item FROM ratings
            WHERE score <> 0 OR reference_check IS NOT NULL OR quality_flags IS NOT NULL
            OR independent_answer IS NOT NULL OR length(trim(comment)) > 0""")}
    items = [item for item in items if item["id"] in rated
             and (not args.dataset or item["dataset"] in args.dataset)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=48) as pool, args.output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("item_id", "risk"))
        for n, result in enumerate(pool.map(classify, items), 1):
            writer.writerow(result)
            if n % 50 == 0:
                handle.flush()
                print(n, flush=True)


if __name__ == "__main__":
    main()

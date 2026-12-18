"""Build liver CT requests locally with the archived prompts (Python 3.10+).

    python build_archived_requests.py cases.csv > requests.jsonl

Use de-identified data only. Each CSV row describes one lesion. Repeat the
same Findings and Impression for all rows of one Encrypted Accession Number.
The output includes report text and IDs. Keep it private. No API is called.
"""

import argparse
import csv
import json
from pathlib import Path

from conversation_prompts_liver_ct import build_user_prompt

HERE = Path(__file__).resolve().parent
ID = "Encrypted Accession Number"
FIELDS = (
    "lesion_id", "size", "location", "arterial_hyperenhancement", "washout",
    "capsule", "change_in_size", "treatment_applied", "has_li_rads_score",
    "li_rads_score", "notes",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    system = (HERE / "archived_system_prompt.txt").read_text(encoding="utf-8")
    schema = json.loads((HERE / "archived_output_schema.json").read_text(encoding="utf-8"))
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
            lesion = {}
            for key in FIELDS:
                value = (row.get(key) or "").strip()
                if value and value.upper() != "NOT SPECIFIED":
                    lesion[key] = value
            lesions.append(lesion)

    for acc, ((findings, impression), lesions) in sorted(cases.items()):
        payload = json.loads(build_user_prompt(acc, findings, impression, lesions))
        payload["output_schema"] = schema
        print(json.dumps({
            "custom_id": f"acc_{acc}",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "metadata": {"accession": acc, "n_lesion_rows": len(lesions)},
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()

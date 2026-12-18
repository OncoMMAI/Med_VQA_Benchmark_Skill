"""
Step 0: Merge CSV (nopdgm) + Excel (pdgm) into a single input stream.
Output: merged_input.jsonl with _source and _pdgm_id metadata.
"""
import csv
import json
import os
import pandas as pd

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "combined", "current")))
CSV_PATH = os.path.join(os.getenv("VQA_SOURCE_DIR", "./vqa_generation/data_sources"), "brain_mri/selected_notes.csv")
XLSX_PATH = os.path.join(os.getenv("VQA_SOURCE_DIR", "./vqa_generation/data_sources"), "brain_mri/pdgm_raw_notes.xlsx")
OUTPUT_PATH = os.path.join(ROOT, "merged_input.jsonl")


def load_csv():
    rows = []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mrn = str(r["mrn"]).zfill(8)
            acc = str(r["accession"])
            rows.append({
                "report_id": acc,
                "image_id": f"{mrn}/{acc}",
                "report_text": r["notes"],
                "_source": "nopdgm",
                "_pdgm_id": None,
            })
    return rows


def load_xlsx():
    df = pd.read_excel(XLSX_PATH, dtype=str)
    rows = []
    for _, r in df.iterrows():
        mrn = str(r["Patient MRN"]).zfill(8)
        acc = str(r["Accession Number"])
        rows.append({
            "report_id": acc,
            "image_id": f"{mrn}/{acc}",
            "report_text": r["Report Text"],
            "_source": "pdgm",
            "_pdgm_id": r["PDGM_ID"],
        })
    return rows


def main():
    nopdgm = load_csv()
    pdgm = load_xlsx()
    print(f"Loaded: nopdgm={len(nopdgm)}, pdgm={len(pdgm)}")

    # Dedup by image_id, prefer pdgm (keeps PDGM_ID)
    by_id = {}
    for r in nopdgm:
        by_id[r["image_id"]] = r
    overlap = 0
    for r in pdgm:
        if r["image_id"] in by_id:
            overlap += 1
        by_id[r["image_id"]] = r
    print(f"Overlap (pdgm overrides nopdgm): {overlap}")

    merged = list(by_id.values())
    with open(OUTPUT_PATH, "w") as f:
        for r in merged:
            f.write(json.dumps(r) + "\n")

    by_src = {}
    for r in merged:
        by_src[r["_source"]] = by_src.get(r["_source"], 0) + 1
    print(f"Total merged: {len(merged)} ({by_src}) -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

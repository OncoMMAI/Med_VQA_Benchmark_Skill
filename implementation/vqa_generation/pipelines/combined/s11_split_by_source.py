"""
Step 11: Split final vqa_dataset_qc.json by _source into nopdgm/ and pdgm/ folders.
- nopdgm: drop _source and _pdgm_id
- pdgm: drop _source, rename _pdgm_id -> PDGM_ID
- Re-number question_id per partition
"""
import json
import os
from collections import Counter

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "combined", "current")))
INPUT_FILE = os.path.join(ROOT, "vqa_dataset_qc.json")
NOPDGM_OUT = os.path.join(os.getenv("VQA_SPLIT_DIR", "./legacy/vqa_generation"), "nopdgm/vqa_dataset.json")
PDGM_OUT = os.path.join(os.getenv("VQA_SPLIT_DIR", "./legacy/vqa_generation"), "pdgm/vqa_dataset.json")


NOPDGM_FIELDS = [
    "question_id", "image_path", "image_id", "modality", "report_type",
    "question", "options", "answer", "question_type", "source_field",
    "cognitive_level", "modality_required"
]
PDGM_FIELDS = [
    "question_id", "PDGM_ID", "image_path", "image_id", "modality", "report_type",
    "question", "options", "answer", "question_type", "source_field",
    "cognitive_level", "modality_required"
]


def print_stats(name, qs):
    if not qs:
        print(f"{name}: empty")
        return
    qt = Counter(q["question_type"] for q in qs)
    rt = Counter(q.get("report_type", "?") for q in qs)
    ans = Counter(q["answer"] for q in qs)
    imgs = set(q["image_id"] for q in qs)
    print(f"\n{name}:")
    print(f"  total: {len(qs)} | T1: {qt.get('type1',0)} | T2: {qt.get('type2',0)}")
    print(f"  unique images: {len(imgs)}")
    print(f"  report types: {dict(rt)}")
    print(f"  answer dist: {dict(sorted(ans.items()))}")
    if any("PDGM_ID" in q for q in qs):
        pdgm_ids = set(q.get("PDGM_ID") for q in qs if q.get("PDGM_ID"))
        print(f"  unique PDGM_IDs: {len(pdgm_ids)}")
        missing = sum(1 for q in qs if not q.get("PDGM_ID"))
        print(f"  records missing PDGM_ID: {missing}")


def main():
    with open(INPUT_FILE) as f:
        dataset = json.load(f)
    print(f"Input: {len(dataset)} questions")

    nopdgm_qs = []
    pdgm_qs = []

    for q in dataset:
        src = q.get("_source")
        if src == "pdgm":
            new_q = {k: q.get(k) for k in PDGM_FIELDS if k != "PDGM_ID"}
            new_q["PDGM_ID"] = q.get("_pdgm_id")
            new_q = {k: new_q.get(k) for k in PDGM_FIELDS}
            pdgm_qs.append(new_q)
        else:
            new_q = {k: q.get(k) for k in NOPDGM_FIELDS}
            nopdgm_qs.append(new_q)

    # Re-number per partition
    for i, q in enumerate(nopdgm_qs):
        prefix = "q1" if q["question_type"] == "type1" else "q2"
    t1_n, t2_n = 0, 0
    for q in nopdgm_qs:
        if q["question_type"] == "type1":
            q["question_id"] = f"q1_{t1_n:05d}"
            t1_n += 1
        else:
            q["question_id"] = f"q2_{t2_n:05d}"
            t2_n += 1
    t1_p, t2_p = 0, 0
    for q in pdgm_qs:
        if q["question_type"] == "type1":
            q["question_id"] = f"q1_{t1_p:05d}"
            t1_p += 1
        else:
            q["question_id"] = f"q2_{t2_p:05d}"
            t2_p += 1

    # Write
    os.makedirs(os.path.dirname(NOPDGM_OUT), exist_ok=True)
    os.makedirs(os.path.dirname(PDGM_OUT), exist_ok=True)
    with open(NOPDGM_OUT, "w") as f:
        json.dump(nopdgm_qs, f, indent=2, ensure_ascii=False)
    with open(PDGM_OUT, "w") as f:
        json.dump(pdgm_qs, f, indent=2, ensure_ascii=False)

    print_stats("nopdgm", nopdgm_qs)
    print_stats("pdgm", pdgm_qs)
    print(f"\n-> {NOPDGM_OUT}")
    print(f"-> {PDGM_OUT}")


if __name__ == "__main__":
    main()

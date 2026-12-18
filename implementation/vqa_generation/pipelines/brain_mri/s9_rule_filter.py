"""
Step 9: Rule-based quality filter (fast, no LLM).
Removes questions requiring non-standard sequences, non-visual questions, duplicates.
Input:  type1_raw.json + type2_raw.json
Output: vqa_dataset.json (merged, filtered, shuffled)
"""
import json
import os
import re
import random
from collections import Counter

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "brain_mri", "current")))

DWI_KEYWORDS = [
    "restricted diffusion", "dwi", "diffusion weighted", "diffusion-weighted",
    "adc", "apparent diffusion"
]
PERFUSION_KEYWORDS = [
    "perfusion", "cbv", "cbf", "rcbv", "dsc", "dce", "permeability",
    "perfusion_elevated"
]
SPECTROSCOPY_KEYWORDS = [
    "spectroscopy", "mrs", "cho/cr", "naa", "choline", "metabolite"
]
NON_VISUAL_KEYWORDS = [
    "clinical history", "patient age", "prior study", "compared to previous",
    "previous imaging", "prior imaging", "interval change",
    "relative to the prior", "compared to the previous"
]
EXCLUDE_FIELDS = {"restricted_diffusion", "perfusion_elevated", "flair_signal_status"}

LABELS = "ABCDE"


def is_excluded(q):
    text = (q.get("question", "") + " " + " ".join(q.get("options", []))).lower()

    if q.get("source_field") in EXCLUDE_FIELDS:
        return True
    for kw in DWI_KEYWORDS + PERFUSION_KEYWORDS + SPECTROSCOPY_KEYWORDS:
        if kw in text:
            return True
    for kw in NON_VISUAL_KEYWORDS:
        if kw in q.get("question", "").lower():
            return True
    return False


def is_valid_format(q):
    options = q.get("options", [])
    # 2..5 options: Type 1 canonical lists collapse to <=5 mutually-exclusive
    # choices; Type 2 remains 2 or 4 (enforced upstream by pydantic).
    if not (2 <= len(options) <= 5):
        return False
    answer = q.get("answer", "").strip().upper()
    if answer not in LABELS[:len(options)]:
        return False
    if not q.get("question", "").strip():
        return False
    for opt in options:
        if not re.sub(r'^[A-Z][\.\)\s]+', '', opt).strip():
            return False
    return True


def assign_modality(q):
    text = (q.get("question", "") + " " + " ".join(q.get("options", []))).lower()
    flair = sum(1 for kw in ["flair", "t2", "edema", "signal abnormality", "hyperintens"] if kw in text)
    t1ce = sum(1 for kw in ["enhance", "contrast", "t1", "necrosis", "ring", "nodular", "cavity"] if kw in text)
    return "T2-FLAIR" if flair > t1ce else "T1ce"


def shuffle_question(q, rng=None):
    options = q.get("options", [])
    n = len(options)
    if n < 2:
        return q
    raw = [re.sub(r'^[A-Z][\.\)\s]+', '', opt).strip() for opt in options]
    current_label = q.get("answer", "").strip().upper()
    try:
        current_idx = LABELS.index(current_label)
        if current_idx >= len(raw):
            return q
        correct_text = raw[current_idx]
    except (ValueError, IndexError):
        return q
    (rng or random.Random(42)).shuffle(raw)
    q["options"] = [f"{LABELS[i]}. {text}" for i, text in enumerate(raw)]
    try:
        q["answer"] = LABELS[raw.index(correct_text)]
    except ValueError:
        pass
    return q


FINAL_FIELDS = [
    "question_id", "image_path", "image_id", "modality", "report_type",
    "question", "options", "answer", "question_type", "source_field",
    "cognitive_level", "modality_required"
]


def main():
    t1_path = os.path.join(ROOT, "type1_raw.json")
    t2_path = os.path.join(ROOT, "type2_raw.json")

    with open(t1_path) as f:
        t1 = json.load(f)
    with open(t2_path) as f:
        t2 = json.load(f)

    print(f"Input: Type 1 = {len(t1)}, Type 2 = {len(t2)}")

    all_qs = t1 + t2
    passed = []
    seen = set()

    for q in all_qs:
        if not is_valid_format(q):
            continue
        if is_excluded(q):
            continue
        dedup_key = (q.get("image_id", ""), q.get("question", ""))
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        q["modality_required"] = assign_modality(q)
        passed.append(q)

    # Sort and re-number
    passed.sort(key=lambda x: (x.get("image_id", ""), x.get("question_type", "")))
    t1_idx, t2_idx = 0, 0
    for q in passed:
        if q["question_type"] == "type1":
            q["question_id"] = f"q1_{t1_idx:05d}"
            t1_idx += 1
        else:
            q["question_id"] = f"q2_{t2_idx:05d}"
            t2_idx += 1

    # Shuffle answer positions
    rng = random.Random(42)
    passed = [shuffle_question(q, rng) for q in passed]

    # Clean to final fields
    clean = [{k: q.get(k) for k in FINAL_FIELDS} for q in passed]

    output_path = os.path.join(ROOT, "vqa_dataset.json")
    with open(output_path, "w") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)

    t1_count = sum(1 for q in clean if q["question_type"] == "type1")
    t2_count = sum(1 for q in clean if q["question_type"] == "type2")
    ans_dist = Counter(q["answer"] for q in clean)
    print(f"Output: {len(clean)} questions (T1:{t1_count} T2:{t2_count})")
    print(f"  Images: {len(set(q['image_id'] for q in clean))}")
    print(f"  Answer dist: {dict(sorted(ans_dist.items()))}")
    print(f"  -> {output_path}")


if __name__ == "__main__":
    main()

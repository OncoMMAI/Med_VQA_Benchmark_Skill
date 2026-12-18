"""
Step 7: Generate Type 1 MCQs from structured fields + templates.
Input:  structured_reports.jsonl + assets/schema.json + assets/answer_pool.json + assets/templates.py
Output: type1_raw.json
"""
import json
import random
import os
import sys

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "combined", "current")))
sys.path.insert(0, os.path.join(CODE_ROOT, "assets"))
from templates import QUESTION_TEMPLATES

TOPIC_EXCLUDE_KEYWORDS = ["mastoid", "sinus", "orbital", "demographics", "history"]


def generate_type1_mcqs(structured_reports, answer_pool, schema):
    rng = random.Random(42)
    questions = []
    qid = 0

    for report in structured_reports:
        report_type = report["report_type"]
        group_schema = schema.get(report_type, schema.get("other", {}))

        for field, details in group_schema.items():
            valid_options = details if isinstance(details, list) else details.get("values", [])

            correct = report["structured"].get(field)
            if not correct or correct == "N/A":
                continue
            if isinstance(correct, list):
                str_vals = [v for v in correct if isinstance(v, str) and v and v != "N/A"]
                if not str_vals:
                    continue
                correct = str_vals[0]
            elif not isinstance(correct, str):
                continue

            pool = [v for v in answer_pool.get(field, []) if v != correct]
            template = QUESTION_TEMPLATES.get(field)
            if not template:
                continue

            if len(valid_options) == 2:
                options_raw = valid_options
            else:
                k = min(3, len(pool))
                if k < 1:
                    pool = [v for v in valid_options if v != correct]
                    k = min(3, len(pool))
                    if k < 1:
                        continue
                distractors = rng.sample(pool, k)
                options_raw = [correct] + distractors
                rng.shuffle(options_raw)

            labels = ["A", "B", "C", "D"]
            options = [f"{labels[i]}. {v}" for i, v in enumerate(options_raw)]

            try:
                answer_label = labels[options_raw.index(correct)]
            except ValueError:
                found = False
                for i, opt in enumerate(options_raw):
                    if correct.lower() in opt.lower() or opt.lower() in correct.lower():
                        answer_label = labels[i]
                        found = True
                        break
                if not found:
                    continue

            questions.append({
                "question_id": f"q1_{qid:05d}",
                "image_path": report.get("image_id"),
                "image_id": report.get("image_id"),
                "modality": "MRI",
                "report_type": report_type,
                "question": template,
                "options": options,
                "answer": answer_label,
                "question_type": "type1",
                "source_field": field,
                "cognitive_level": None,
                "_source": report.get("_source"),
                "_pdgm_id": report.get("_pdgm_id"),
            })
            qid += 1

    return questions


def main():
    with open(os.path.join(ROOT, "structured_reports.jsonl")) as f:
        reports = [json.loads(line) for line in f]
    with open(os.path.join(CODE_ROOT, "assets", "answer_pool.json")) as f:
        answer_pool = json.load(f)
    with open(os.path.join(CODE_ROOT, "assets", "schema.json")) as f:
        schema = json.load(f)

    questions = generate_type1_mcqs(reports, answer_pool, schema)

    # Topic filter
    topic_related = []
    for q in questions:
        text = (q["question"] + " " + q["source_field"]).lower()
        if any(kw in text for kw in TOPIC_EXCLUDE_KEYWORDS):
            continue
        topic_related.append(q)

    output_path = os.path.join(ROOT, "type1_raw.json")
    with open(output_path, "w") as f:
        json.dump(topic_related, f, indent=2)

    print(f"Type 1: {len(topic_related)} questions -> {output_path}")


if __name__ == "__main__":
    main()

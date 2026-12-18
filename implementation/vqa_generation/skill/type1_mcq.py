"""
Type 1 MCQ generation — pure code, no LLM calls.

Usage:
    from templates.type1_mcq import generate_type1_mcqs
    questions = generate_type1_mcqs(structured_reports, answer_pool, schema)
"""

import json
import random
from typing import Any


def generate_type1_mcqs(
    structured_reports: list[dict],
    answer_pool: dict[str, list[str]],
    schema: dict[str, dict[str, list[str]]],
    question_templates: dict[str, str],
) -> list[dict]:
    """
    Generate Type 1 standardized MCQs from structured report data.

    Args:
        structured_reports: list of records with keys:
            report_id, image_path, modality, report_type, structured (dict of field->value)
        answer_pool: dict mapping field name to list of all observed values
        schema: dict mapping report_type to dict of field->allowed_values
        question_templates: dict mapping field name to question string

    Returns:
        list of MCQ dicts matching output_schema.json
    """
    rng = random.Random(42)
    questions = []
    qid = 0

    for report in structured_reports:
        report_type = report.get("report_type", "other")
        group_schema = schema.get(report_type, {})

        for field, allowed_values in group_schema.items():
            correct = report.get("structured", {}).get(field)

            # Skip missing or uninformative values
            if not correct or correct in ("N/A", "unknown", ""):
                continue

            template = question_templates.get(field)
            if not template:
                continue

            pool = [v for v in answer_pool.get(field, []) if v != correct]

            if len(allowed_values) == 2:
                # Binary field (yes/no) — 2 choices only
                options_raw = list(allowed_values)
                if correct not in options_raw:
                    continue
            else:
                # Multi-value field — 4 choices
                k = min(3, len(pool))
                if k < 1:
                    # Not enough distractors available — skip
                    continue
                distractors = rng.sample(pool, k)
                options_raw = [correct] + distractors
                rng.shuffle(options_raw)

            labels = ["A", "B", "C", "D"][: len(options_raw)]
            options = [f"{label}. {value}" for label, value in zip(labels, options_raw)]

            try:
                answer_label = labels[options_raw.index(correct)]
            except ValueError:
                continue

            questions.append(
                {
                    "question_id": f"q1_{qid:05d}",
                    "image_path": report.get("image_path", ""),
                    "modality": report.get("modality", "unknown"),
                    "report_type": report_type,
                    "question": template,
                    "options": options,
                    "answer": answer_label,
                    "question_type": "type1",
                    "source_field": field,
                    "cognitive_level": None,
                }
            )
            qid += 1

    return questions


if __name__ == "__main__":
    # Minimal smoke test with synthetic data
    schema = {
        "pre-op": {
            "has_tumor": ["yes", "no"],
            "tumor_location": ["liver", "kidney", "lung", "pancreas"],
        }
    }
    answer_pool = {
        "has_tumor": ["yes", "no"],
        "tumor_location": ["liver", "kidney", "lung", "pancreas"],
    }
    templates = {
        "has_tumor": "Is there a tumor present in this image?",
        "tumor_location": "In which organ is the tumor located?",
    }
    reports = [
        {
            "report_id": "001",
            "image_path": "images/001.dcm",
            "modality": "CT",
            "report_type": "pre-op",
            "structured": {"has_tumor": "yes", "tumor_location": "liver"},
        }
    ]

    result = generate_type1_mcqs(reports, answer_pool, schema, templates)
    print(json.dumps(result, indent=2))

import json
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assets.templates import QUESTION_TEMPLATES

def generate_type1_mcqs(structured_reports, answer_pool, schema):
    rng = random.Random(42)
    questions = []
    qid = 0

    for report in structured_reports:
        structured = report.get("structured_notes", {})
        
        for field, correct in structured.items():
            # Skip unknown or None values
            if correct is None or str(correct).lower() == "unknown":
                continue

            template = QUESTION_TEMPLATES.get(field)
            if not template:
                continue

            # Logic: Treat fields with [normal, abnormal, unknown] as binary (normal/abnormal)
            # Most medical fields here follow this pattern.
            vals = schema.get(field, [])
            is_binary = len(vals) <= 2 or (len(vals) == 3 and "unknown" in vals)

            if is_binary:
                # Use a fixed 2-option set: [normal, abnormal]
                # Remove 'unknown' from options if present
                options_raw = [v for v in vals if v != "unknown"]
                if len(options_raw) < 2:
                    # Fallback for fields that might only have 1 value in schema
                    continue 
            else:
                # Multi-value: Ensure exactly 4 options
                correct_str = str(correct)
                pool = [v for v in answer_pool.get(field, []) if v != correct_str]
                
                if len(pool) < 3:
                    # Fill from schema if pool is too small
                    schema_vals = [v for v in vals if v != correct_str]
                    pool = sorted(set(pool + schema_vals))
                
                if len(pool) < 3:
                    # Still not enough? Skip this question
                    continue
                    
                distractors = rng.sample(pool, 3)
                options_raw = [correct_str] + distractors
                rng.shuffle(options_raw)

            labels = ["A", "B", "C", "D"]
            num_opts = len(options_raw)
            current_labels = labels[:num_opts]
            
            options = [f"{current_labels[i]}. {v}" for i, v in enumerate(options_raw)]
            answer_label = current_labels[options_raw.index(str(correct))]

            questions.append({
                "question_id": f"q1_{qid:05d}",
                "image_path": f"path/to/image/{report.get('acc', 'unknown')}.dcm",
                "image_id": report.get("acc", "unknown"),
                "modality": "CT",
                "report_type": "lung_screening",
                "question": template,
                "options": options,
                "answer": answer_label,
                "question_type": "type1",
                "source_field": field,
                "cognitive_level": None
            })
            qid += 1

    return questions

if __name__ == "__main__":
    with open(os.path.join(os.getenv("VQA_SOURCE_DIR", "./vqa_generation/data_sources"), "lung_ct/reports.json"), 'r') as f:
        structured_reports = json.load(f)
    with open("./vqa_generation/pipelines/lung_ct/assets/answer_pool.json", 'r') as f:
        answer_pool = json.load(f)
    with open("./vqa_generation/pipelines/lung_ct/assets/schema.json", 'r') as f:
        schema = json.load(f)

    type1_qs = generate_type1_mcqs(structured_reports, answer_pool, schema)
    with open(os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/type1_questions.json"), "w") as f:
        json.dump(type1_qs, f, indent=2)
    print(f"Generated {len(type1_qs)} Type 1 questions.")

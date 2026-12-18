import json
import os

def code_quality_checks(question):
    required = ["question_id", "image_path", "question", "options", "answer", "question_type"]
    for field in required:
        if field not in question or not question[field]:
            return False, f"missing field: {field}"
    
    n_opts = len(question["options"])
    if n_opts not in [2, 4]:
        return False, f"wrong option count: {n_opts}"
    
    valid_labels = ["A", "B", "C", "D"][:n_opts]
    if question["answer"] not in valid_labels:
        return False, f"answer label out of range: {question['answer']}"
    
    return True, None

def merge_and_export():
    type1_path = os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/type1_questions.json")
    type2_path = os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/type2_dry_run.json")
    output_path = os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/vqa_dataset.json")
    
    with open(type1_path, 'r') as f:
        type1_qs = json.load(f)
    
    with open(type2_path, 'r') as f:
        type2_data = json.load(f)
    
    # Flatten Type 2 data
    type2_qs = []
    for entry in type2_data:
        img_id = entry["image_id"]
        for i, q in enumerate(entry["questions"]):
            q_item = {
                "question_id": f"q2_{img_id}_{i:02d}",
                "image_path": f"path/to/image/{img_id}.dcm",
                "image_id": img_id,
                "modality": "CT",
                "report_type": "lung_screening",
                "question": q["question"],
                "options": q["options"],
                "answer": q["answer"],
                "question_type": "type2",
                "source_field": None,
                "cognitive_level": q["cognitive_level"]
            }
            type2_qs.append(q_item)

    all_qs = type1_qs + type2_qs
    
    # Quality filter
    filtered_qs = []
    dropped_count = 0
    for q in all_qs:
        pass_check, reason = code_quality_checks(q)
        if pass_check:
            filtered_qs.append(q)
        else:
            dropped_count += 1
            
    # Sort by image_path then question_type
    filtered_qs.sort(key=lambda x: (x["image_path"], x["question_type"]))
    
    with open(output_path, 'w') as f:
        json.dump(filtered_qs, f, indent=2)
        
    # Summary
    unique_images = len(set(q["image_path"] for q in filtered_qs))
    t1_count = len([q for q in filtered_qs if q["question_type"] == "type1"])
    t2_count = len([q for q in filtered_qs if q["question_type"] == "type2"])
    
    print(f"VQA dataset generated:")
    print(f"  Type 1 questions: {t1_count}")
    print(f"  Type 2 questions: {t2_count}")
    print(f"  Total: {len(filtered_qs)}")
    print(f"  Unique images: {unique_images}")
    print(f"  Questions dropped by quality filter: {dropped_count}")

if __name__ == "__main__":
    merge_and_export()

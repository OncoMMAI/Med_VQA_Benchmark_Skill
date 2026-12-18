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

def merge():
    t1_path = os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/type1_filtered.json")
    t2_path = os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/type2_all.json")
    out_path = os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/vqa_dataset.json")
    
    if not os.path.exists(t1_path):
        print("Type 1 file missing")
        return
    
    with open(t1_path, 'r') as f:
        all_qs = json.load(f)
        
    if os.path.exists(t2_path):
        with open(t2_path, 'r') as f:
            t2_qs = json.load(f)
            all_qs.extend(t2_qs)
            
    filtered = []
    for q in all_qs:
        pass_check, _ = code_quality_checks(q)
        if pass_check:
            filtered.append(q)
            
    filtered.sort(key=lambda x: (x["image_path"], x["question_type"]))
    
    with open(out_path, 'w') as f:
        json.dump(filtered, f, indent=2)
    
    print(f"Final dataset exported to {out_path}")
    print(f"Total questions: {len(filtered)}")
    print(f"Unique images: {len(set(q['image_path'] for q in filtered))}")

if __name__ == "__main__":
    merge()

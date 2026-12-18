import os
import json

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

if __name__ == "__main__":
    with open(os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/type1_questions.json"), 'r') as f:
        qs = json.load(f)
    
    filtered = []
    dropped = 0
    for q in qs:
        pass_check, _ = code_quality_checks(q)
        if pass_check:
            filtered.append(q)
        else:
            dropped += 1
            
    with open(os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/type1_filtered.json"), "w") as f:
        json.dump(filtered, f, indent=2)
    
    print(f"Type 1: {len(filtered)} passed, {dropped} dropped.")

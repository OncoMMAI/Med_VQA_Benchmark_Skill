import json
from collections import defaultdict
import os

def build_pool(input_file, output_file):
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    pool = defaultdict(set)
    for record in data:
        structured = record.get('structured_notes', {})
        for field, value in structured.items():
            if value is not None and value != "unknown":
                pool[field].add(str(value))
    
    answer_pool = {k: sorted(list(v)) for k, v in pool.items()}
    
    with open(output_file, 'w') as f:
        json.dump(answer_pool, f, indent=2)
    print(f"Answer pool saved to {output_file}")

if __name__ == "__main__":
    input_path = os.path.join(os.getenv("VQA_SOURCE_DIR", "./vqa_generation/data_sources"), "lung_ct/reports.json")
    output_path = "./vqa_generation/pipelines/lung_ct/assets/answer_pool.json"
    build_pool(input_path, output_path)

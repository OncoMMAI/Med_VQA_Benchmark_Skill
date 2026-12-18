import os
import json
from collections import defaultdict

def extract_schema(input_file):
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    schema = defaultdict(set)
    for record in data:
        structured = record.get('structured_notes', {})
        for field, value in structured.items():
            if value is not None:
                schema[field].add(str(value))
    
    # Convert sets to sorted lists for JSON serialization
    final_schema = {field: sorted(list(values)) for field, values in schema.items()}
    return final_schema

if __name__ == "__main__":
    input_path = os.path.join(os.getenv("VQA_SOURCE_DIR", "./vqa_generation/data_sources"), "lung_ct/reports.json")
    schema = extract_schema(input_path)
    
    with open("./vqa_generation/pipelines/lung_ct/assets/schema.json", "w") as f:
        json.dump(schema, f, indent=2)
    print("Schema extracted and saved to assets/schema.json")

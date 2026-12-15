import json
import os

with open("./vqa_generation/data_sources/lung_ct/sample_500.json", 'r') as f:
    data = json.load(f)

chunk_size = 50
for i in range(0, len(data), chunk_size):
    chunk = data[i:i + chunk_size]
    with open(f"./artifacts/vqa_generation/lung_ct/current/chunk_{i//chunk_size}.json", 'w') as f:
        json.dump(chunk, f)

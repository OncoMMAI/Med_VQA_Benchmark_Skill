import json
import os

with open(os.path.join(os.getenv("VQA_SOURCE_DIR", "./vqa_generation/data_sources"), "lung_ct/reports.json"), 'r') as f:
    data = json.load(f)

chunk_size = 50
for i in range(0, len(data), chunk_size):
    chunk = data[i:i + chunk_size]
    with open(fos.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/chunk_{i//chunk_size}.json"), 'w') as f:
        json.dump(chunk, f)

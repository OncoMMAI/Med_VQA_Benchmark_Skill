import os
import json
with open(os.path.join(os.getenv("VQA_SOURCE_DIR", "./vqa_generation/data_sources"), "lung_ct/reports.json"), 'r') as f:
    data = json.load(f)
with open(os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/reports_for_t2.json"), "w") as f:
    json.dump(data, f)

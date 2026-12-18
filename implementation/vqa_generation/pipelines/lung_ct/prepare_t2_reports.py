import json
with open("./vqa_generation/data_sources/lung_ct/reports.json", 'r') as f:
    data = json.load(f)
with open("./artifacts/vqa_generation/lung_ct/current/reports_for_t2.json", "w") as f:
    json.dump(data, f)

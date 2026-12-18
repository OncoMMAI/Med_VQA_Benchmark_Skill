import os
import argparse
import concurrent.futures
import glob
import hashlib
import json
import sqlite3
import urllib.request
from pathlib import Path
from functools import lru_cache

import nibabel as nib
import yaml

ROOT = Path(__file__).resolve().parents[2]
STATE = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "radiologist_review"
OUT = STATE / "filter_pilot/results.jsonl"
COHORTS = dict(liver_ct="Liver CT", liver_mri="Liver MRI", lung_ct="Lung CT",
               pdgm_new="Brain MRI", brain_mri_new="Brain MRI")
PROMPT = (ROOT / "paper/prompts/revision_llm_filter_prompts.md").read_text()
MODEL = os.getenv("VQA_SCREEN_MODEL", "screen")

def section(title):
    return PROMPT.split("## " + title + "\n", 1)[1].split("\n## ", 1)[0]

@lru_cache(maxsize=None)
def image_config(path):
    return yaml.safe_load(path.read_text())


@lru_cache(maxsize=4096)
def volume_metadata(path):
    image = nib.load(str(path))
    return {"source_volume_shape": image.shape[:3],
            "source_voxel_spacing_mm": [round(float(x), 3) for x in image.header.get_zooms()[:3]]}


def inventory(item):
    path = Path(item["path"])
    cfg = image_config(ROOT / item["config"])
    if item["mode"] == "nifti":
        labels = []
        if path.is_file():
            name = path.name.lower()
            if item["dataset"] == "pancreas_ct":
                label = "Abdominal CT, one current series; contrast phase unverified"
            elif item["dataset"] == "lung_ct":
                label = "Chest CT, one current series"
            elif "_t1ca_" in name:
                label = "Contrast-enhanced T1"
            elif "flair" in name or ("_fla_" in name and item["required"] == ["T2-FLAIR"]):
                label = "FLAIR"
            else:
                label = "Unknown MRI sequence (single delivered volume)"
            labels.append((label, path))
        else:
            patterns = cfg.get("nifti_patterns", {"T1": "*T1c_bias.nii.gz", "T2": "*FLAIR_bias.nii.gz"})
            for key in item["required"]:
                pattern = patterns.get(key)
                matches = glob.glob(str(path / pattern)) if pattern else []
                if matches:
                    labels.append(("FLAIR" if "flair" in Path(matches[0]).name.lower()
                                   else "Contrast-enhanced T1" if "t1c" in Path(matches[0]).name.lower()
                                   else "Unknown MRI sequence", Path(matches[0])))
        series = [{"label": label, **volume_metadata(file)} for label, file in labels]
        return {"series": series, "format": "benchmark axial slice montages, target visibility and anatomical coverage unknown",
                "inventory_scope": "These are the only delivered series; no separate prior examination is delivered."}
    patterns = cfg.get("pil_patterns", {})
    names = {"AP":"Arterial", "PVP":"Portal venous", "DP":"Delayed", "Delay":"Delayed", "Portal_venous":"Portal venous"}
    series = []
    for key in item["required"]:
        pattern = patterns.get(key, patterns.get("default", "*.png")).format(type=key)
        matches = glob.glob(str(path / pattern))
        if matches:
            series.append({"label": names.get(key, key), "matching_files": len(matches)})
    return {"series": series, "format": "benchmark axial slice montages, target visibility and anatomical coverage unknown",
            "inventory_scope": "These are the only delivered phase/sequence groups. File counts may count preassembled montages."}

def classify(item):
    cohort = COHORTS[item["dataset"]]
    data = dict(question=item["question"], choices=item["choices"], reference_key=item["answer"],
                question_type=item["type"], delivered_input_inventory=inventory(item))
    system = section("Shared system instructions") + "\n" + section(cohort + " prompt rules")
    payload = dict(model=MODEL, temperature=0, max_tokens=512, chat_template_kwargs={"enable_thinking":False},
                   response_format={"type":"json_object"}, messages=[dict(role="system",content=system),
                   dict(role="user",content=json.dumps(data))])
    request = urllib.request.Request(os.getenv("VQA_SCREEN_URL", "http://127.0.0.1:8015/v1/chat/completions"),
                                      data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                result = json.loads(json.load(response)["choices"][0]["message"]["content"])
            if result.get("decision") in {"keep","exclude","review"} and result.get("reason_code"):
                return {"item":item["id"], "dataset":item["dataset"], "type":item["type"],
                        "model":MODEL, "prompt_sha256":hashlib.sha256(system.encode()).hexdigest(),
                        **{k:result[k] for k in ("decision","reason_code")}}
        except (OSError, ValueError, KeyError):
            continue
    raise RuntimeError("No valid response for " + item["id"])

def main():
    parser = argparse.ArgumentParser(description="Run the answerability pilot on previously rated items.")
    parser.add_argument("--dataset", action="append", choices=COHORTS)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    db = sqlite3.connect((STATE / "review.sqlite3").as_uri() + "?mode=ro", uri=True)
    rated = {row[0] for row in db.execute("""SELECT DISTINCT item FROM ratings
        WHERE score <> 0 OR reference_check IS NOT NULL OR quality_flags IS NOT NULL
        OR independent_answer IS NOT NULL OR length(trim(comment)) > 0""")}
    items = [i for i in json.loads((STATE / "panel.json").read_text())["items"] if i["id"] in rated]
    if args.dataset:
        items = [item for item in items if item["dataset"] in args.dataset]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool, args.output.open("w") as handle:
        for n, record in enumerate(pool.map(classify, items), 1):
            handle.write(json.dumps(record) + "\n")
            if n % 50 == 0:
                print(n, flush=True)

if __name__ == "__main__":
    main()

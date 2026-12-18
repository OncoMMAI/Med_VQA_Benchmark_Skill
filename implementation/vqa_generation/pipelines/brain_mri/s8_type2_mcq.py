"""
Step 8: Generate Type 2 MCQs via LLM with checkpoint/resume.
Input:  structured_reports.jsonl
Output: type2_raw.json (+ type2_checkpoint.jsonl for resume)
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pydantic import BaseModel, field_validator
from typing import Literal, List
from tqdm import tqdm
from llm_utils import call_llm

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "brain_mri", "current")))

with open(os.path.join(CODE_ROOT, "assets", "llm_config.json")) as f:
    LLM_CONFIG = json.load(f)

# Concurrency: env override lets an Azure run use more workers than the local
# vLLM default without editing the committed config.
MAX_WORKERS = int(os.environ.get("VQA_LLM_MAX_WORKERS", LLM_CONFIG.get("max_workers", 8)))

INPUT_FILE = os.path.join(ROOT, "structured_reports.jsonl")
OUTPUT_FILE = os.path.join(ROOT, "type2_raw.json")
CHECKPOINT_FILE = os.path.join(ROOT, "type2_checkpoint.jsonl")


class MCQ(BaseModel):
    question: str
    options: List[str]
    answer: Literal["A", "B", "C", "D"]
    cognitive_level: Literal["perception", "characterization", "diagnosis"]

    @field_validator("options")
    @classmethod
    def check_option_count(cls, v):
        if len(v) not in (2, 4):
            raise ValueError(f"expected 2 or 4 options, got {len(v)}")
        return v


def robust_json_extract(raw: str) -> list:
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("no JSON array found")
    return json.loads(raw[start:end + 1])


with open(os.path.join(CODE_ROOT, "templates", "type2_prompt.txt")) as f:
    PROMPT_TEMPLATE = f.read()


def process_report(report):
    report_id = report.get("report_id", "unknown")
    findings = report.get("parsed_findings", "")
    impression = report.get("parsed_impression", "")
    if isinstance(findings, dict):
        findings = json.dumps(findings)
    if isinstance(impression, dict):
        impression = json.dumps(impression)

    prompt = PROMPT_TEMPLATE.format(
        parsed_findings=findings,
        parsed_impression=impression,
    )

    try:
        content = call_llm(prompt, temperature=0.7, timeout=600)

        raw_items = robust_json_extract(content)
        valid_items = []
        for item in raw_items:
            try:
                validated = MCQ.model_validate(item)
                item_dict = validated.model_dump()
                item_dict["image_id"] = report.get("image_id")
                item_dict["image_path"] = report.get("image_id")
                item_dict["report_type"] = report.get("report_type", "other")
                valid_items.append(item_dict)
            except Exception:
                continue
        return report_id, valid_items
    except Exception as e:
        print(f"[ERROR] {report_id}: {e}")
        return report_id, None


def main():
    with open(INPUT_FILE) as f:
        reports = [json.loads(line) for line in f]

    # Resume from checkpoint
    done_ids = set()
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE) as f:
            for line in f:
                done_ids.add(json.loads(line).get("_source_report_id", ""))

    pending = [r for r in reports if r.get("report_id") not in done_ids]
    print(f"Total: {len(reports)} | Done: {len(done_ids)} | Pending: {len(pending)}")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_report, r): r for r in pending}
        with open(CHECKPOINT_FILE, "a") as cp:
            for future in tqdm(as_completed(futures), total=len(pending), desc="Type 2"):
                report_id, questions = future.result()
                if questions:
                    for q in questions:
                        q["_source_report_id"] = report_id
                        cp.write(json.dumps(q) + "\n")

    # Consolidate
    final = []
    qid = 0
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE) as f:
            for line in f:
                item = json.loads(line)
                item["question_id"] = f"q2_{qid:05d}"
                item["modality"] = "MRI"
                item["question_type"] = "type2"
                item["source_field"] = None
                item.pop("_source_report_id", None)
                final.append(item)
                qid += 1

    with open(OUTPUT_FILE, "w") as f:
        json.dump(final, f, indent=2)

    print(f"Done. {len(final)} Type 2 questions -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

"""
Step 1: Tag reports with cancer status and filter to cancer-positive only.
Input:  merged_input.jsonl with {report_id, image_id, report_text, _source, _pdgm_id}
Output: filtered_reports.jsonl
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from llm_utils import call_llm

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "combined", "current")))
PROMPT_PATH = os.path.join(CODE_ROOT, "prompts", "p0_tag.txt")
MAX_WORKERS = 8


def load_prompt():
    with open(PROMPT_PATH) as f:
        return f.read()


def tag_report(report, prompt):
    full_prompt = prompt.format(report_text=report["report_text"])
    try:
        response = call_llm(full_prompt, temperature=0)
        start = response.find("{")
        end = response.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("No JSON found")
        data = json.loads(response[start:end + 1])
        report["cancer_tag"] = data.get("cancer_tag", "no")
        report["report_type"] = data.get("report_type", "other")
        report["cancer_type"] = data.get("cancer_type", "N/A")
        return report
    except Exception as e:
        print(f"Error tagging {report.get('report_id')}: {e}")
        return None


def main(input_jsonl: str, output_file: str = "filtered_reports.jsonl"):
    prompt = load_prompt()

    # Read jsonl (pre-populated by s0_merge with _source, _pdgm_id)
    reports = []
    with open(input_jsonl) as f:
        for line in f:
            reports.append(json.loads(line))

    print(f"Loaded {len(reports)} reports from {input_jsonl}")

    # Tag in parallel
    tagged = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(tag_report, r, prompt): r for r in reports}
        for future in tqdm(as_completed(futures), total=len(reports), desc="Tagging"):
            res = future.result()
            if res:
                tagged.append(res)

    # Filter to cancer-positive
    cancer_reports = [r for r in tagged if r.get("cancer_tag") == "yes"]

    output_path = os.path.join(ROOT, output_file)
    with open(output_path, "w") as f:
        for r in cancer_reports:
            f.write(json.dumps(r) + "\n")

    print(f"Tagged: {len(tagged)} | Cancer-positive: {len(cancer_reports)} -> {output_path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python s1_tag_filter.py <merged_input.jsonl>")
        sys.exit(1)
    main(sys.argv[1])

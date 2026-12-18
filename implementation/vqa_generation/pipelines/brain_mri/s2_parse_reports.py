"""
Step 2: Parse reports into findings/impression/notes.
Input:  filtered_reports.jsonl
Output: filtered_reports.jsonl (in-place update with parsed_* fields)
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from llm_utils import call_llm

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "brain_mri", "current")))
INPUT_FILE = os.path.join(ROOT, "filtered_reports.jsonl")
PROMPT_PATH = os.path.join(CODE_ROOT, "prompts", "p1_parse.txt")
MAX_WORKERS = int(os.environ.get("VQA_LLM_MAX_WORKERS", "8"))


def load_prompt():
    with open(PROMPT_PATH) as f:
        return f.read()


def process_report(report, prompt):
    full_prompt = prompt.format(report_text=report.get("report_text", ""))
    try:
        response = call_llm(full_prompt)
        start = response.find("{")
        end = response.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("No JSON found")
        data = json.loads(response[start:end + 1])
        report["parsed_findings"] = data.get("findings", "")
        report["parsed_impression"] = data.get("impression", "")
        report["parsed_notes"] = data.get("notes", "")
        return report
    except Exception as e:
        print(f"Error parsing {report.get('report_id')}: {e}")
        return None


def main():
    prompt = load_prompt()

    with open(INPUT_FILE) as f:
        reports = [json.loads(line) for line in f]

    print(f"Parsing {len(reports)} reports...")

    parsed = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_report, r, prompt): r for r in reports}
        for future in tqdm(as_completed(futures), total=len(reports)):
            res = future.result()
            if res:
                parsed.append(res)

    with open(INPUT_FILE, "w") as f:
        for r in parsed:
            f.write(json.dumps(r) + "\n")

    print(f"Parsed {len(parsed)} reports -> {INPUT_FILE}")


if __name__ == "__main__":
    main()

"""
Step 5: Extract structured field values from each report using the schema.
Input:  filtered_reports.jsonl + assets/schema.json
Output: structured_reports.jsonl
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from llm_utils import call_llm

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "brain_mri", "current")))
INPUT_FILE = os.path.join(ROOT, "filtered_reports.jsonl")
SCHEMA_PATH = os.path.join(CODE_ROOT, "assets", "schema.json")
PROMPT_PATH = os.path.join(CODE_ROOT, "prompts", "p4_structurize.txt")
OUTPUT_FILE = os.path.join(ROOT, "structured_reports.jsonl")
MAX_WORKERS = 8


def process_report(report, schema, prompt_template):
    report_type = report.get("report_type", "other")
    group_schema = schema.get(report_type, schema.get("other", {}))
    field_list = list(group_schema.keys())

    findings = report.get("parsed_findings", "")
    impression = report.get("parsed_impression", "")
    if isinstance(findings, dict):
        findings = json.dumps(findings)
    if isinstance(impression, dict):
        impression = json.dumps(impression)

    prompt = prompt_template.format(
        field_list=field_list,
        parsed_findings=findings,
        parsed_impression=impression,
    )

    try:
        response = call_llm(prompt)
        start = response.find("{")
        end = response.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("No JSON found")
        structured_data = json.loads(response[start:end + 1])

        final = {}
        for field in field_list:
            final[field] = structured_data.get(field, "N/A")

        report["structured"] = final
        return report
    except Exception as e:
        print(f"Error on {report.get('report_id')}: {e}")
        return None


def main():
    with open(SCHEMA_PATH) as f:
        schema = json.load(f)
    with open(PROMPT_PATH) as f:
        prompt_template = f.read()
    with open(INPUT_FILE) as f:
        reports = [json.loads(line) for line in f]

    print(f"Structurizing {len(reports)} reports...")

    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_report, r, schema, prompt_template): r for r in reports}
        for future in tqdm(as_completed(futures), total=len(reports)):
            res = future.result()
            if res:
                results.append(res)

    with open(OUTPUT_FILE, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"Saved {len(results)} structured reports -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

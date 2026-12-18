"""
Step 3: Induce structured field schema from parsed reports.
Input:  filtered_reports.jsonl
Output: assets/schema.json
"""
import json
import os
import random
from collections import defaultdict
from llm_utils import call_llm

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "brain_mri", "current")))
INPUT_FILE = os.path.join(ROOT, "filtered_reports.jsonl")
PROMPT_PATH = os.path.join(CODE_ROOT, "prompts", "p2_schema.txt")
OUTPUT_FILE = os.path.join(CODE_ROOT, "assets", "schema.json")

TOPIC = "brain"
TOPIC_INCLUDE = "Tumor location (e.g., thalamus, lobes), tumor size/dimensions, enhancement patterns (e.g., ring-enhancing, nodular), edema/FLAIR signal, mass effect/midline shift, hydrocephalus/ventricle size, intratumoral hemorrhage, and indicators of recurrence/progression."
TOPIC_EXCLUDE = "Patient demographics, non-imaging clinical history (e.g., specific chemotherapy drugs, biopsy molecular markers), administrative data, non-brain findings (e.g., mastoid effusions, sinuses), and technical MRI sequence details (e.g., Tesla strength, specific sequence names)."


def load_prompt():
    with open(PROMPT_PATH) as f:
        return f.read()


def induce_group_schema(report_type, reports, prompt):
    sample_size = min(50, len(reports))
    sample = random.Random(42).sample(reports, sample_size)

    excerpts = []
    for r in sample:
        findings = r.get("parsed_findings", "")
        impression = r.get("parsed_impression", "")
        if isinstance(findings, dict):
            findings = json.dumps(findings)
        if isinstance(impression, dict):
            impression = json.dumps(impression)
        text = f"{findings}\n{impression}"
        if not text.strip():
            text = r.get("report_text", "")
        excerpts.append(text)

    full_prompt = prompt.format(
        TOPIC=TOPIC,
        N=sample_size,
        report_type=report_type,
        TOPIC_INCLUDE=TOPIC_INCLUDE,
        TOPIC_EXCLUDE=TOPIC_EXCLUDE,
        excerpts="\n---\n".join(excerpts)
    )

    try:
        response = call_llm(full_prompt)
        start = response.find("{")
        end = response.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("No JSON found")
        return json.loads(response[start:end + 1])
    except Exception as e:
        print(f"Error inducing schema for {report_type}: {e}")
        return {}


def main():
    prompt = load_prompt()

    with open(INPUT_FILE) as f:
        reports = [json.loads(line) for line in f]

    groups = defaultdict(list)
    for r in reports:
        groups[r.get("report_type", "other")].append(r)

    full_schema = {}
    for report_type, group_reports in groups.items():
        print(f"Inducing schema for {report_type} ({len(group_reports)} reports)...")
        full_schema[report_type] = induce_group_schema(report_type, group_reports, prompt)

    with open(OUTPUT_FILE, "w") as f:
        json.dump(full_schema, f, indent=2)

    print(f"Schema saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

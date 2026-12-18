"""
Step 4: Generate question templates for each schema field.
Input:  assets/schema.json
Output: assets/templates.py
"""
import json
import os
from llm_utils import call_llm

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "brain_mri", "current")))
SCHEMA_PATH = os.path.join(CODE_ROOT, "assets", "schema.json")
PROMPT_PATH = os.path.join(CODE_ROOT, "prompts", "p3_template.txt")
OUTPUT_FILE = os.path.join(CODE_ROOT, "assets", "templates.py")

TOPIC = "brain"


def main():
    with open(SCHEMA_PATH) as f:
        schema = json.load(f)

    with open(PROMPT_PATH) as f:
        prompt_text = f.read()

    all_fields = {}
    for group_schema in schema.values():
        for field, details in group_schema.items():
            if isinstance(details, list):
                all_fields[field] = details
            else:
                all_fields[field] = details.get("values", [])

    full_prompt = prompt_text.format(TOPIC=TOPIC, schema=json.dumps(all_fields, indent=2))

    response = call_llm(full_prompt)
    start = response.find("{")
    end = response.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON found in LLM response")
    templates = json.loads(response[start:end + 1])

    with open(OUTPUT_FILE, "w") as f:
        f.write(f"QUESTION_TEMPLATES = {json.dumps(templates, indent=2)}\n")

    print(f"Generated {len(templates)} templates -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

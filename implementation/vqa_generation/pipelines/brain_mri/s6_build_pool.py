"""
Step 6: Build and normalize answer pool from structured reports.
Input:  structured_reports.jsonl + assets/schema.json
Output: assets/answer_pool.json
"""
import json
import os
from collections import defaultdict
from llm_utils import call_llm

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(os.getenv("VQA_ARTIFACTS_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts")), "vqa_generation", "brain_mri", "current")))
INPUT_FILE = os.path.join(ROOT, "structured_reports.jsonl")
SCHEMA_PATH = os.path.join(CODE_ROOT, "assets", "schema.json")
OUTPUT_FILE = os.path.join(CODE_ROOT, "assets", "answer_pool.json")


def build_raw_pool():
    pool = defaultdict(set)
    with open(INPUT_FILE) as f:
        for line in f:
            record = json.loads(line)
            for field, value in record.get("structured", {}).items():
                if not value or value == "N/A":
                    continue
                if isinstance(value, list):
                    for v in value:
                        if isinstance(v, str) and v and v != "N/A":
                            pool[field].add(v)
                elif isinstance(value, str):
                    pool[field].add(value)
    return {k: sorted(list(v)) for k, v in pool.items()}


def get_valid_options(schema):
    all_valid = {}
    for group in schema.values():
        for field, details in group.items():
            options = details if isinstance(details, list) else details.get("values", [])
            if field not in all_valid or len(options) > len(all_valid[field]):
                all_valid[field] = options
    return all_valid


def normalize_field(field, values, valid_options):
    if not values or not valid_options:
        return values

    prompt = f"""Map observed values to the closest valid option. Return JSON array of {{"observed":"...","normalized":"..."}}.
If no match, use "N/A".

Field: {field}
Valid options: {valid_options}
Observed: {json.dumps(values)}"""

    try:
        response = call_llm(prompt, temperature=0)
        start = response.find("[")
        end = response.rfind("]")
        if start == -1 or end == -1:
            return values
        mappings = json.loads(response[start:end + 1])
        normalized = set()
        for m in mappings:
            norm = m.get("normalized")
            if norm in valid_options:
                normalized.add(norm)
        return sorted(list(normalized)) if normalized else values
    except Exception:
        return values


def main():
    raw_pool = build_raw_pool()
    print(f"Raw pool: {len(raw_pool)} fields")

    with open(SCHEMA_PATH) as f:
        schema = json.load(f)
    valid_options = get_valid_options(schema)

    normalized_pool = {}
    for field, values in raw_pool.items():
        opts = valid_options.get(field, [])
        if opts:
            print(f"  Normalizing {field}...")
            normalized_pool[field] = normalize_field(field, values, opts)
        else:
            normalized_pool[field] = values

    with open(OUTPUT_FILE, "w") as f:
        json.dump(normalized_pool, f, indent=2)

    print(f"Answer pool saved -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

"""
Step 10: LLM-based quality check with high parallelism and checkpoint/resume.
Operates on the rule-filtered vqa_dataset.json.

Optimizations vs naive approach:
- 32 parallel workers (saturate local model throughput)
- Minimal prompt (short input -> faster generation)
- Structured output constraint (just JSON bool + short reason)
- Checkpoint every result (kill-safe, resume without re-processing)
- Conservative on errors (auto-pass if LLM fails — already rule-filtered)

Input:  vqa_dataset.json
Output: vqa_dataset_qc.json + qc_rejected.json
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from llm_utils import call_llm

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("VQA_OUTPUT_DIR", os.path.join(CODE_ROOT, "..", "..", "..", "artifacts", "vqa_generation", "brain_mri", "current")))
INPUT_FILE = os.path.join(ROOT, "vqa_dataset.json")
CHECKPOINT_FILE = os.path.join(ROOT, "qc_checkpoint.jsonl")
OUTPUT_FILE = os.path.join(ROOT, "vqa_dataset_qc.json")
REJECTED_FILE = os.path.join(ROOT, "qc_rejected.json")

MAX_WORKERS = 32

# Optimized prompt: minimal context, constrained output format.
# Key insight from prior run analysis:
#   - 53% rejections = temporal comparison (needs prior imaging)
#   - 19% = needs clinical history / references "the report"
#   - 12% = ambiguous/debatable answer
#   - 16% = poorly constructed options
# The prompt targets exactly these failure modes.
PROMPT = """Judge this brain MRI VQA question. Reply ONLY with JSON.

FAIL if:
- Requires prior/comparison imaging (words like "new", "interval", "progression", "compared to")
- Requires clinical history or references "the report"
- Answer is ambiguous among options
- Options are poorly constructed (redundant, overlapping, or multi-item lists)

PASS if answerable from a single brain MRI image with one clear correct answer.

{{"pass":true}} or {{"pass":false,"reason":"<10 words max>"}}

Q: {question}
Opts: {options}
Ans: {answer}"""


def check_one(q):
    opts = " | ".join(q["options"])
    prompt = PROMPT.format(question=q["question"], options=opts, answer=q["answer"])
    try:
        resp = call_llm(prompt, temperature=0, timeout=120)
        start = resp.find("{")
        end = resp.rfind("}")
        if start == -1 or end == -1:
            return q["question_id"], True, "parse_error"
        result = json.loads(resp[start:end + 1])
        passed = result.get("pass", True)
        reason = result.get("reason", "ok")
        return q["question_id"], passed, reason
    except Exception as e:
        return q["question_id"], True, f"error:{e}"


def main():
    with open(INPUT_FILE) as f:
        dataset = json.load(f)
    print(f"Input: {len(dataset)} questions")

    # Load checkpoint
    processed = {}
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE) as f:
            for line in f:
                entry = json.loads(line)
                processed[entry["qid"]] = entry
        print(f"Checkpoint: {len(processed)} done")

    pending = [q for q in dataset if q["question_id"] not in processed]
    print(f"Pending: {len(pending)} | Workers: {MAX_WORKERS}")

    if not pending:
        print("Nothing to do.")
    else:
        completed = 0
        start_time = time.time()

        with open(CHECKPOINT_FILE, "a") as cp:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = {executor.submit(check_one, q): q for q in pending}
                for future in as_completed(futures):
                    qid, passed, reason = future.result()
                    entry = {"qid": qid, "pass": passed, "reason": reason}
                    processed[qid] = entry
                    cp.write(json.dumps(entry) + "\n")
                    cp.flush()

                    completed += 1
                    if completed % 50 == 0:
                        elapsed = time.time() - start_time
                        rate = completed / elapsed
                        remaining = (len(pending) - completed) / rate
                        print(f"  {completed}/{len(pending)} | "
                              f"{rate:.1f} q/s | ~{remaining/60:.0f}min left")

    # Build output
    passed_qs = []
    rejected_qs = []
    for q in dataset:
        verdict = processed.get(q["question_id"], {})
        if verdict.get("pass", True):
            passed_qs.append(q)
        else:
            q["_reject_reason"] = verdict.get("reason", "unknown")
            rejected_qs.append(q)

    # Re-number
    t1_idx, t2_idx = 0, 0
    for q in passed_qs:
        if q["question_type"] == "type1":
            q["question_id"] = f"q1_{t1_idx:05d}"
            t1_idx += 1
        else:
            q["question_id"] = f"q2_{t2_idx:05d}"
            t2_idx += 1

    with open(OUTPUT_FILE, "w") as f:
        json.dump(passed_qs, f, indent=2, ensure_ascii=False)
    with open(REJECTED_FILE, "w") as f:
        json.dump(rejected_qs, f, indent=2, ensure_ascii=False)

    print(f"\nDone: {len(passed_qs)} passed, {len(rejected_qs)} rejected")
    print(f"  -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

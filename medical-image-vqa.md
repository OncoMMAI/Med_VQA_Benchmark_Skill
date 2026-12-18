---
name: medical-image-vqa
description: "Use this skill when given a dataset of medical images paired with radiology reports, and the goal is to generate a VQA (Visual Question Answering) dataset for model evaluation. The skill produces two types of MCQ questions per report: structured questions derived from a schema of high-frequency clinical features (Type 1), and free-form questions generated from the report content (Type 2). Triggers: any mention of radiology reports, medical VQA, image-report pairs, clinical question generation, or benchmark dataset creation from medical records."
compatibility: "Requires access to a secure LLM API endpoint and a local execution environment (Claude Code on secure server recommended for PHI data)"
---

# Medical Image VQA Generation

## Why this skill exists

Given a collection of medical images and their paired radiology reports, this skill produces a structured VQA dataset suitable for benchmarking AI models on medical image understanding.

The model being evaluated sees **only the image** — never the report. Every question must therefore be answerable from visual inspection alone.

This skill is designed to be **dataset-agnostic**: it samples and observes the data first, then adapts its strategy. Do not assume modality, report format, or disease type in advance.

Two variables are established early and carried through the entire pipeline:
- **`ROOT`** — the output folder (e.g. `lung_ct_vqa/`). All files live here.
- **`TOPIC`** — the clinical focus derived from the data (e.g. `"lung"`, `"liver"`, `"brain"`). All generated questions must be relevant to this topic.

---

## Privacy notice

Medical reports contain PHI. Before running any step:
- Confirm the LLM API endpoint is approved for this data
- Do not transmit raw report text to external APIs unless explicitly cleared
- Where possible, send only aggregated statistics or structured outputs to the LLM, not raw report content

---

## Overview

```
Raw data (reports + images)
        │
        ▼
   Pre-step: Quick survey & root folder creation
        │           (establishes ROOT and TOPIC)
        ▼
   LLM Config: Ask user for API endpoint   ← human input required
        │
        ▼
   Step 0: Explore & filter
        │
        ▼
   Step 1: Parse reports
        │
        ▼
   Step 2: Induce schema        ← human review required
        │       (TOPIC-scoped)
        ▼
   Step 3: Generate question templates   ← human review required
        │       (TOPIC-scoped)
        ▼
   Step 4: Build answer pool
        │
        ├──────────────────────┐
        ▼                      ▼
   Step 5a: Type 1 MCQ    Step 5b: Type 2 MCQ
   (pure code,              (LLM per report,
    TOPIC-filtered)          TOPIC-scoped prompt)
        │                      │
        └──────────┬───────────┘
                   ▼
            Step 6: Quality filter
                   │  (includes TOPIC-relevance check)
                   ▼
            Step 7: Export JSON
```

Steps 2, 3, and LLM Config require human input before proceeding. Pause and show output to the user at these points.

**At the very start of execution**, before any other action, call `TodoWrite` to create a task list with all pipeline steps:

```
Pre-step: Quick survey & root folder creation
LLM Config: API endpoint setup
Step 0: Explore & filter
Step 1: Parse reports
Step 2: Induce schema  [human review]
Step 3: Generate question templates  [human review]
Step 4: Build answer pool
Step 5a: Type 1 MCQ generation
Step 5b: Type 2 MCQ generation
Step 6: Quality filter
Step 7: Export JSON
Step 8: Shuffle answer positions
```

Mark each step `in_progress` when starting it and `completed` when done.

---

## Pre-step: Quick survey & root folder creation

**Goal**: Read a handful of reports to understand the data category, then create a single root output folder. Every file, subfolder, script, and virtual environment created in subsequent steps goes inside this folder.

### Survey

Read 3–5 reports at random — just open them and skim the text. Do **not** call an LLM yet; this is a human-readable scan. No virtual environment is needed for this survey.

```python
import os, random
rng = random.Random(42)

report_dir = "<path_to_reports>"
files = [f for f in os.listdir(report_dir) if os.path.isfile(os.path.join(report_dir, f))]
sample = rng.sample(sorted(files), min(5, len(files)))

for f in sample:
    print(f"=== {f} ===")
    print(open(os.path.join(report_dir, f), errors="replace").read()[:600])
    print()
```

From this quick read, determine:
- **Imaging modality** — CT, MRI, X-ray, ultrasound, pathology, etc.
- **Organ / body region** — liver, lung, breast, brain, etc. → this becomes **`TOPIC`**
- **Clinical context** — oncology, screening, emergency, etc.
- **Report language and structure** — free text, templated sections, bilingual, etc.

Summarize your findings in one sentence, e.g.:  
> "Pre-operative CT reports for liver tumors, structured with FINDINGS / IMPRESSION sections, in English."
> TOPIC = "liver"

Show this summary to the user and confirm it is correct before continuing.

### Establish TOPIC

Based on the survey, set the `TOPIC` variable — a short lowercase keyword for the primary organ/body region (e.g. `"lung"`, `"liver"`, `"brain"`). This variable is referenced by all downstream steps to ensure every generated question is relevant to the clinical focus of the dataset.

Also define two lists based on the TOPIC:

- **`TOPIC_INCLUDE`**: findings that are in-scope (e.g. for lung: nodules, emphysema, consolidation, pleural effusion, bronchiectasis, atelectasis, fibrosis, lung-RADS, mediastinal lymphadenopathy)
- **`TOPIC_EXCLUDE`**: findings that are out-of-scope (e.g. for lung: cardiomegaly, coronary artery calcification, pericardial effusion, hiatal hernia, liver/spleen/kidney findings, spine/rib findings)

These lists are dataset-specific. Use clinical knowledge to draft them, then show to the user for confirmation.

### Create the root folder

Based on your summary, pick a short, descriptive folder name in `snake_case`, e.g. `liver_ct_vqa`, `lung_xray_vqa`, `brain_mri_vqa`.

```python
import os

ROOT = "<descriptive_name>_vqa"   # e.g. "liver_ct_vqa"
for sub in ["assets", "templates", "prompts", "checkpoints", "examples"]:
    os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
print(f"Root folder: {ROOT}/")
```

**All files and subfolders created in every subsequent step — including Python scripts, prompt text files, and data files — must live inside `ROOT/`.** Use `os.path.join(ROOT, ...)` for every path throughout the pipeline.

Tell the user the folder name and ask them to confirm before proceeding.

### Environment setup

**After ROOT is confirmed**, create and activate an isolated Python environment inside ROOT.

```bash
ROOT="<descriptive_name>_vqa"   # same name confirmed above

# Prefer uv if available
if command -v uv &>/dev/null; then
    uv venv "$ROOT/.venv"
    source "$ROOT/.venv/bin/activate"
    uv pip install pydantic requests tqdm
else
    python3 -m venv "$ROOT/.venv"
    source "$ROOT/.venv/bin/activate"
    pip install pydantic requests tqdm
fi
```

All subsequent scripts must run inside this environment. Do not install packages globally. The venv lives at `ROOT/.venv` — fully self-contained within the project folder.

---

## LLM Backend Configuration

**Goal**: Before any LLM calls are made, determine which API endpoint and model to use. **Do not assume or guess — ask the user.**

### Human input required

Present the following questions to the user and wait for their answers:

```
Before we proceed, I need to know which LLM backend to use for batch generation.

1. API URL — e.g. http://localhost:8003/v1/chat/completions (vLLM/Ollama)
              or https://api.openai.com/v1/chat/completions (OpenAI)
2. Model name — e.g. gemma4, gpt-4o, llama3
3. API key — required? If yes, provide the key or env var name (e.g. $OPENAI_API_KEY)
4. Max concurrency — how many parallel requests? (default: 8)
```

**Do not proceed until the user provides at least the API URL and model name.**

### Save configuration

Write the user's answers to `ROOT/assets/llm_config.json`:

```json
{
  "api_url": "http://localhost:8003/v1/chat/completions",
  "model_name": "gemma4",
  "api_key": null,
  "max_workers": 8
}
```

### Shared API caller

Write a reusable helper to `ROOT/llm_utils.py`. All subsequent LLM calls in the pipeline (Steps 0b, 1, 4a, 5b) must use this function — never call the API directly or use Claude Code's Agent tool as an LLM substitute.

```python
import json
import requests
import os

_config = None

def _load_config():
    global _config
    if _config is None:
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "llm_config.json")
        with open(config_path) as f:
            _config = json.load(f)
    return _config

def call_llm(prompt: str, temperature: float = 0.7, timeout: int = 180) -> str:
    """Send a chat completion request to the configured LLM backend.
    Returns the raw content string from the first choice."""
    cfg = _load_config()
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"

    payload = {
        "model": cfg["model_name"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    resp = requests.post(cfg["api_url"], json=payload, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]
```

### Connectivity test

Before proceeding, run a quick smoke test:

```python
from llm_utils import call_llm
print(call_llm("Return the JSON object: {\"status\": \"ok\"}", temperature=0))
```

If this fails, ask the user to verify the API URL and model name. **Do not continue until the test passes.**

---

## Step 0: Explore & filter

**Goal**: Understand the dataset, discard non-cancer cases, group remaining reports by clinical context.

### 0a. Initial exploration

Before doing anything, sample and inspect:

```python
import os, random, json
rng = random.Random(42)

report_dir = "<path_to_reports>"
files = os.listdir(report_dir)
print(f"Total reports: {len(files)}")

sample = rng.sample(sorted(files), min(30, len(files)))
for f in sample[:5]:
    print(open(os.path.join(report_dir, f)).read()[:500])
    print("---")
```

Observe:
- What format are the reports? (structured sections, free text, templates)
- What languages / encodings?
- Are there obvious non-clinical fields (patient ID, date) that should be stripped?
- **What field(s) uniquely identify an image?** Look at the file names, directory structure, and report metadata. The identifier might be an accession number, a patient MRN, a study UID, a filename stem, or a combination. Record your finding — this becomes `image_id` in all downstream outputs. Do not assume a field name in advance.

### 0b. Tag each report

For each report, use the LLM to assign three tags. Send only the report text — not the image path or any PII fields you have already stripped.

Write this prompt to `ROOT/prompts/p0_tag.txt` before running. Prompt (`ROOT/prompts/p0_tag.txt`):

```
You are a clinical NLP assistant. Read the following radiology report and return a JSON object with exactly these fields:

- cancer_tag: "yes" or "no" — is there evidence of malignancy?
- report_type: one of "screening", "pre-op", "follow-up", "other"
- cancer_type: the specific cancer type if identifiable, otherwise "N/A"

Return only valid JSON. No explanation.

Report:
{report_text}
```

**Dry run first.** Before processing all reports, run on 3–5 samples and print the raw LLM response. Verify the JSON is valid and the fields make sense before continuing to the full batch.

Run this over all reports. Save results to `ROOT/filtered_reports.jsonl`, one object per line:

```json
{"report_id": "001", "cancer_tag": "yes", "report_type": "pre-op", "cancer_type": "hepatocellular carcinoma", "image_path": "...", "report_text": "..."}
```

### 0c. Filter & group

Keep only `cancer_tag == "yes"`. Group by `report_type`.

Print a summary before continuing:
```
Total after filtering: N
  screening: N
  pre-op: N
  follow-up: N
  other: N
```

Show this to the user and confirm they want to proceed.

---

## Step 1: Parse reports

**Goal**: Extract the clinically meaningful content from each report, discarding administrative noise.

### Decision tree

```
For each report_type group:
    Sample 20–30 reports and inspect manually
        │
        ├── Format is consistent and machine-readable
        │   (fixed section headers like FINDINGS / IMPRESSION)
        │   → Write regex rules to extract those sections
        │
        ├── Format varies across reports (historical changes,
        │   different templates, free prose)
        │   → Use LLM extraction
        │
        └── Mixed (some structured, some not)
            → Apply regex first, fall back to LLM for failures
```

### LLM extraction prompt (`ROOT/prompts/p1_parse.txt`)

```
You are a radiology report parser. Extract the clinically meaningful content from the report below.

Return a JSON object with:
- findings: the imaging observations (what was seen)
- impression: the diagnostic conclusion
- notes: any other clinically relevant information not captured above (or empty string)

Ignore patient demographics, dates, referring physician names, and administrative content.
Return only valid JSON.

Report:
{report_text}
```

**Dry run first.** Before processing all reports, run the extraction (regex or LLM) on 3–5 samples. Print the parsed output and confirm the fields look correct before running the full batch.

Output: append `parsed_findings`, `parsed_impression`, `parsed_notes` to each record in `ROOT/filtered_reports.jsonl`.

---

## Step 2: Induce schema

**Goal**: Identify the clinical features that appear frequently enough across reports to form standardized questions.

This step requires **human review before proceeding**.

### 2a. Stratified sampling

For each `report_type` group, sample 30–50 parsed reports. Send only `parsed_findings` and `parsed_impression` to the LLM — not the full raw report.

Prompt (`ROOT/prompts/p2_schema.txt`):

```
You are a clinical feature extraction expert specializing in {TOPIC} imaging. Below are {N} radiology report excerpts from {report_type} cases.

Identify the clinical features that appear frequently and consistently across these reports.
For each feature:
1. Give it a short snake_case field name
2. List all values it can take (be exhaustive but not redundant)
3. Mark whether it is binary (yes/no only) or multi-value

SCOPE CONSTRAINT:
- Only include features directly related to {TOPIC} anatomy and pathology.
- Include: {TOPIC_INCLUDE}
- Exclude: {TOPIC_EXCLUDE}
- Only include features that a radiologist could determine by looking at the image alone — not features that require clinical history, lab results, or patient metadata.

Return a JSON schema object. Example format:
{
  "has_tumor": ["yes", "no"],
  "tumor_laterality": ["left", "right", "bilateral", "midline", "N/A"],
  "tumor_size_category": ["<1cm", "1-3cm", ">3cm", "N/A"]
}

Report excerpts:
{excerpts}
```

Run separately for each `report_type` group. Produce a draft `ROOT/assets/schema.json`:

```json
{
  "screening": {
    "has_finding": ["yes", "no"],
    "finding_location": ["left lung", "right lung", "bilateral", "other", "N/A"]
  },
  "pre-op": {
    "cancer_type": ["hepatocellular carcinoma", "cholangiocarcinoma", "..."],
    "tumor_laterality": ["left", "right", "bilateral", "midline"],
    "tumor_location": ["liver", "kidney", "lung", "pancreas", "..."],
    "tumor_size_category": ["<1cm", "1-3cm", ">3cm"],
    "vascular_invasion": ["yes", "no", "suspected", "N/A"]
  }
}
```

### 2b. Human review checkpoint

**STOP. Show `ROOT/assets/schema.json` to the user.**

Ask them to verify:
- Are all fields visually assessable from the image?
- Are any important features missing?
- Are any values ambiguous or redundant?

Do not proceed until the user confirms the schema.

### 2c. Coverage validation

Run the confirmed schema against all filtered reports. Count how many reports have at least one field that cannot be filled (value not in schema, or LLM returns "unknown").

```
Coverage report:
  Total reports: N
  Fully covered: N (X%)
  Partially covered: N (Y%)
  Not covered: N (Z%)
```

If `not covered > 10%`, flag this to the user and offer to iterate the schema.

---

## Step 3: Generate question templates

**Goal**: For each schema field, produce a natural English question that will be shown to the model at evaluation time.

This step requires **human review before proceeding**.

### LLM generation

Send the confirmed schema to the LLM. Prompt (`ROOT/prompts/p3_template.txt`):

```
You are a medical VQA question designer specializing in {TOPIC} imaging. For each field in the schema below, write a clear, natural question that a radiologist would ask when evaluating a {TOPIC} image.

Rules:
- The question must be answerable from the {TOPIC} image alone
- Use radiological terminology appropriate to {TOPIC} imaging
- For binary fields (only "yes"/"no" values), write a yes/no question
- For multi-value fields, write a "which" or "where" or "what" question
- Do not reference the report or any clinical history in the question
- Every question must be relevant to {TOPIC} — do not generate questions about unrelated organ systems

Return a JSON object mapping field name to question string.

Schema:
{schema}
```

Output example:
```json
{
  "has_tumor": "Is there a tumor present in this image?",
  "tumor_laterality": "On which side is the tumor located?",
  "tumor_location": "In which organ or anatomical region is the tumor located?",
  "tumor_size_category": "How would you categorize the size of the tumor?",
  "vascular_invasion": "Is there evidence of vascular invasion?"
}
```

### Human review checkpoint

**STOP. Show the question templates to the user.**

Ask them to check:
- Do the questions read naturally?
- Are any questions ambiguous or unanswerable from the image?
- Any phrasing they want to change?

After approval, write to `ROOT/assets/templates.py` using the Write tool:

```python
QUESTION_TEMPLATES = {
    "has_tumor": "Is there a tumor present in this image?",
    # ... rest of confirmed templates
}
```

---

## Step 4: Build answer pool

**Goal**: Produce a global inventory of all values that actually appear in the data for each schema field. This pool is used to generate distractors for Type 1 MCQs.

### 4a. Structurize all reports

For each filtered report, use the LLM to extract the value for each schema field.

Prompt:
```
Given this radiology report excerpt and the schema below, extract the value for each field.
If a field is not mentioned or not determinable, use "N/A".
Return only valid JSON matching the schema keys.

Schema fields: {field_list}
Report: {parsed_findings} {parsed_impression}
```

**Dry run first.** Run on 3–5 reports. Print the extracted field values and verify they align with the schema values and are reasonable before running the full batch.

Save structured results to `ROOT/structured_reports.jsonl`.

### 4b. Build pool

```python
from collections import defaultdict
import json

pool = defaultdict(set)

with open("structured_reports.jsonl") as f:
    for line in f:
        record = json.loads(line)
        for field, value in record["structured"].items():
            if value and value != "N/A":
                pool[field].add(value)

answer_pool = {k: sorted(v) for k, v in pool.items()}

import os
os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
with open(os.path.join(ROOT, "assets", "answer_pool.json"), "w") as f:
    json.dump(answer_pool, f, indent=2)
```

### 4c. Normalize

Review the pool for synonymous values (e.g. "left lobe of liver" vs "left hepatic lobe"). Use LLM or manual rules to merge them. Update `ROOT/assets/answer_pool.json`.

---

## Step 5a: Type 1 MCQ generation (pure code)

**No LLM calls in this step.** Load templates and answer pool, generate all questions programmatically.

Write the implementation to `ROOT/templates/type1_mcq.py` using the Write tool. Run it from inside the ROOT folder (`cd ROOT && python templates/type1_mcq.py`) so the relative imports resolve correctly.

### TOPIC filtering

After generating all Type 1 questions, split them by topic relevance:

1. Check each question's `source_field` against the `TOPIC_EXCLUDE` list defined in the Pre-step.
2. Save topic-relevant questions to `ROOT/type1_{TOPIC}_only.json`
3. Save excluded questions to `ROOT/type1_non_{TOPIC}.json` (kept for potential future use)
4. Report the split to the user:
   ```
   Type 1 TOPIC filter:
     {TOPIC}-related: N questions → type1_{TOPIC}_only.json
     Non-{TOPIC}:     N questions → type1_non_{TOPIC}.json (backup)
   ```
5. Only the `{TOPIC}_only` file proceeds to Step 6 and Step 7.

Reference implementation (`ROOT/templates/type1_mcq.py`):

```python
import json, random, sys, os
rng = random.Random(42)
# Allow importing from ROOT/assets/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assets.templates import QUESTION_TEMPLATES

def generate_type1_mcqs(structured_reports, answer_pool, schema):
    questions = []
    qid = 0

    for report in structured_reports:
        report_type = report["report_type"]
        group_schema = schema[report_type]

        for field in group_schema:
            correct = report["structured"].get(field)
            if not correct or correct == "N/A":
                continue

            pool = [v for v in answer_pool.get(field, []) if v != correct]
            template = QUESTION_TEMPLATES.get(field)
            if not template:
                continue

            if len(group_schema[field]) == 2:
                # Binary field — 2-choice
                options_raw = group_schema[field]
            else:
                # Multi-value — 4-choice with random distractors
                k = min(3, len(pool))
                if k < 1:
                    continue
                distractors = rng.sample(pool, k)
                options_raw = [correct] + distractors
                rng.shuffle(options_raw)

            labels = ["A", "B", "C", "D"]
            options = [f"{labels[i]}. {v}" for i, v in enumerate(options_raw)]
            answer_label = labels[options_raw.index(correct)]

            questions.append({
                "question_id": f"q1_{qid:05d}",
                "image_path": report["image_path"],
                "modality": report.get("modality", "unknown"),
                "report_type": report_type,
                "question": template,
                "options": options,
                "answer": answer_label,
                "question_type": "type1",
                "source_field": field,
                "cognitive_level": None
            })
            qid += 1

    return questions
```

---

## Step 5b: Type 2 MCQ generation (LLM)

**Goal**: For each report, generate 5–10 bespoke MCQ questions that cover different aspects of the image.

**Dry run first.** Before running the full batch, call the LLM on 3–5 reports. Print the raw response and the Pydantic-validated output. Confirm the questions are well-formed and the JSON pipeline works end-to-end before scaling up.

Write this prompt to `ROOT/templates/type2_prompt.txt`. The prompt must include TOPIC, TOPIC_INCLUDE, and TOPIC_EXCLUDE to constrain the question scope. Prompt (`ROOT/templates/type2_prompt.txt`):

```
You are an expert medical VQA question designer specializing in {TOPIC} imaging. Given the radiology report below, generate between 5 and 10 multiple-choice questions that focus EXCLUSIVELY on {TOPIC}-related findings.

SCOPE — Only generate questions about:
{TOPIC_INCLUDE}

DO NOT generate questions about:
{TOPIC_EXCLUDE}

Rules:
1. VISUAL ANSWERABILITY: Every question must be answerable from the {TOPIC} image alone. Do not ask about patient history, lab values, symptoms, or anything not visible in an image.
2. COGNITIVE DIVERSITY: Cover different levels —
   - Perception: what {TOPIC} structures or findings are visible
   - Characterization: properties of the {TOPIC} finding (size, shape, location, margins, density)
   - Diagnosis: most likely {TOPIC}-related interpretation
3. ANSWER QUALITY: Each question has exactly 4 options (A/B/C/D), except yes/no questions which have 2 (A/B). The correct answer must be unambiguous. Distractors should be clinically plausible but clearly wrong given the report.
4. COUNT: Generate more questions for information-rich reports, fewer for simple ones.
5. If the report contains NO {TOPIC}-related findings, return an empty array: []

Return a JSON array. Each element:
{
  "question": "...",
  "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
  "answer": "A",
  "cognitive_level": "perception" | "characterization" | "diagnosis"
}

Return ONLY the JSON array. No explanation.

Report:
{parsed_findings}
{parsed_impression}
```

### Batch runner

Write a standalone script to `ROOT/generate_type2.py`. This script must:
- Read configuration from `ROOT/assets/llm_config.json`
- Use `requests` to call the API directly (NOT Claude Code's Agent tool)
- Use `ThreadPoolExecutor` for concurrency
- Support checkpoint-based resumption

```python
import json
import requests
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pydantic import BaseModel, field_validator
from typing import Literal, List
from tqdm import tqdm

# ── Configuration (read from ROOT/assets/llm_config.json) ───────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(ROOT, "assets", "llm_config.json")) as f:
    LLM_CONFIG = json.load(f)

API_URL = LLM_CONFIG["api_url"]
MODEL_NAME = LLM_CONFIG["model_name"]
API_KEY = LLM_CONFIG.get("api_key")
MAX_WORKERS = LLM_CONFIG.get("max_workers", 8)

INPUT_FILE = os.path.join(ROOT, "structured_reports.jsonl")  # adjust per dataset
OUTPUT_FILE = os.path.join(ROOT, "type2_all.json")
CHECKPOINT_FILE = os.path.join(ROOT, "type2_checkpoint.jsonl")

# ── Pydantic model ──────────────────────────────────────────────────────────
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

# ── Robust JSON extractor ───────────────────────────────────────────────────
def robust_json_extract(raw: str) -> list:
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("no JSON array found in response")
    return json.loads(raw[start:end + 1])

# ── Read the TOPIC-scoped prompt template ────────────────────────────────────
with open(os.path.join(ROOT, "templates", "type2_prompt.txt")) as f:
    PROMPT_TEMPLATE = f.read()

# ── Per-report processing ────────────────────────────────────────────────────
def process_report(report):
    report_id = report.get("report_id", "unknown")
    prompt = PROMPT_TEMPLATE.format(
        parsed_findings=report.get("parsed_findings", ""),
        parsed_impression=report.get("parsed_impression", ""),
    )

    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
    }

    try:
        response = requests.post(API_URL, json=payload, headers=headers, timeout=180)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]

        raw_items = robust_json_extract(content)
        valid_items = []
        for item in raw_items:
            try:
                validated = MCQ.model_validate(item)
                item_dict = validated.model_dump()
                item_dict["image_id"] = report.get("image_id")
                valid_items.append(item_dict)
            except Exception:
                continue
        return report_id, valid_items
    except Exception as e:
        print(f"[ERROR] report {report_id}: {e}")
        return report_id, None

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    # Load reports (adjust loading logic per dataset format)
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
            for future in tqdm(as_completed(futures), total=len(pending), desc="Type 2 MCQs"):
                report_id, questions = future.result()
                if questions:
                    for q in questions:
                        q["_source_report_id"] = report_id
                        cp.write(json.dumps(q) + "\n")
                else:
                    print(f"Failed or empty: {report_id}")

    # Consolidate checkpoint into final output
    final = []
    with open(CHECKPOINT_FILE) as f:
        for line in f:
            final.append(json.loads(line))
    with open(OUTPUT_FILE, "w") as f:
        json.dump(final, f, indent=2)
    print(f"Done. {len(final)} Type 2 questions → {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
```

**Important**: This script is a reference template. When writing the actual `ROOT/generate_type2.py`, adapt `INPUT_FILE` and the report loading logic to match the dataset's actual file format (JSON, JSONL, etc.) as discovered in earlier steps.

---

## Step 6: Quality filter

Run both question sets through these filters. Apply in order — stop at first failure.

Write this prompt to `ROOT/templates/quality_check_prompt.txt`. Prompt (`ROOT/templates/quality_check_prompt.txt`):

```
You are evaluating the quality of a medical VQA question intended for image-only model evaluation.

Check the following:
1. VISUAL: Can this question be answered by looking at a medical image, without reading any clinical report or knowing patient history?
2. UNIQUE: Is there exactly one correct answer among the options?
3. CLEAR: Is the question unambiguous and well-formed?

Return JSON: {"pass": true} or {"pass": false, "reason": "..."}

Question: {question}
Options: {options}
Correct answer: {answer}
```

### Code filters (no LLM needed)

```python
LABELS = "ABCDEFGHIJ"

def code_quality_checks(question):
    # JSON completeness
    required = ["question_id", "image_path", "question", "options", "answer", "question_type"]
    for field in required:
        if field not in question or not question[field]:
            return False, f"missing field: {field}"

    # Option count (support 2–10)
    n_opts = len(question["options"])
    if n_opts < 2:
        return False, f"too few options: {n_opts}"

    # Answer label must be a single letter within range
    answer = question["answer"]
    valid_labels = list(LABELS[:n_opts])
    if len(answer) != 1 or answer not in valid_labels:
        return False, f"answer label invalid: {repr(answer)} (expected one of {valid_labels})"

    # Answer label must actually appear in the options list
    # options format: ["A. text", "B. text", ...]
    option_labels = [opt.split(".")[0].strip() for opt in question["options"]]
    if answer not in option_labels:
        return False, f"answer label '{answer}' not found in options: {option_labels}"

    return True, None
```

### TOPIC relevance filter (for Type 2 questions)

Type 1 questions are already filtered by `source_field` in Step 5a. For Type 2 questions (LLM-generated), apply a keyword-based relevance check as an additional safety net:

```python
def topic_relevance_check(question, topic_exclude_keywords):
    """Check that the question text does not primarily concern an excluded topic.
    topic_exclude_keywords: list of lowercase strings from TOPIC_EXCLUDE."""
    q_lower = question["question"].lower()
    opts_lower = " ".join(question["options"]).lower()
    combined = q_lower + " " + opts_lower

    for kw in topic_exclude_keywords:
        if kw in combined:
            return False, f"off-topic keyword: {kw}"
    return True, None
```

Save questions that fail this check to `ROOT/type2_off_topic.json` for review — do not silently discard them. Report the count to the user.

### Deduplication

For each image, check if two questions from the same question_type are near-identical. Simple heuristic: if question strings share > 80% of tokens, drop the duplicate.

---

## Step 7: Export

Merge Type 1 and Type 2 into a single list. Sort by `image_path` then `question_type`.

Output (`assets/output_schema.json` defines the contract):

```json
[
  {
    "question_id": "q1_00001",
    "image_path": "images/case_001.dcm",
    "image_id": "<value discovered in Step 0a>",
    "modality": "CT",
    "report_type": "pre-op",
    "question": "Is there a tumor present in this image?",
    "options": ["A. Yes", "B. No"],
    "answer": "A",
    "question_type": "type1",
    "source_field": "has_tumor",
    "cognitive_level": null
  },
  {
    "question_id": "q2_00001",
    "image_path": "images/case_001.dcm",
    "image_id": "<value discovered in Step 0a>",
    "modality": "CT",
    "report_type": "pre-op",
    "question": "Where is the primary tumor located?",
    "options": ["A. Left lobe of liver", "B. Right kidney", "C. Lung", "D. Pancreas"],
    "answer": "A",
    "question_type": "type2",
    "source_field": null,
    "cognitive_level": "perception"
  }
]
```

Save to `ROOT/vqa_dataset.json`. Print a summary:

```
VQA dataset generated:
  Type 1 questions: N
  Type 2 questions: N
  Total: N
  Unique images: N
  Modalities: CT (N), MRI (N)
  Report types: pre-op (N), screening (N), follow-up (N)
  Questions per image: avg N, min N, max N
```

---

## Step 8: Shuffle answer positions

**Goal**: Redistribute correct answers uniformly across all option positions (A/B/C/D/…) so that the dataset does not have a positional bias that models could exploit.

This step runs after Step 7 and operates entirely in code — no LLM calls needed.

### Why this matters

LLM-generated questions (Type 2) and programmatically shuffled Type 1 options may both tend to place the correct answer in position A more often than others. A model evaluated on a biased dataset could inflate its score simply by always picking A. This step breaks that pattern.

### Implementation

Write the script to `ROOT/shuffle_answers.py` using the Write tool:

```python
import json
import random
rng = random.Random(42)
import os
from collections import Counter

LABELS = "ABCDEFGHIJ"  # supports up to 10 options

def shuffle_question(q):
    options = q["options"]
    n = len(options)
    if n < 2:
        return q  # malformed — leave untouched

    # Strip label prefixes ("A. ", "B. ", etc.) to get raw text
    raw = []
    for opt in options:
        # Handle formats: "A. text", "A) text", "A text"
        if len(opt) >= 2 and opt[0].isalpha() and opt[1] in (". ", ") "):
            raw.append(opt[2:].strip())
        elif len(opt) >= 3 and opt[0].isalpha() and opt[1] == "." and opt[2] == " ":
            raw.append(opt[3:].strip())
        else:
            raw.append(opt.strip())

    # Identify correct answer text before shuffling
    current_label = q["answer"].strip().upper()
    current_idx = LABELS.index(current_label) if current_label in LABELS else 0
    correct_text = raw[current_idx]

    # Shuffle raw texts
    rng.shuffle(raw)

    # Rebuild options with new labels
    q["options"] = [f"{LABELS[i]}. {text}" for i, text in enumerate(raw)]

    # Update answer label to wherever correct_text landed
    new_idx = raw.index(correct_text)
    q["answer"] = LABELS[new_idx]

    return q


def main():
    ROOT = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(ROOT, "vqa_dataset.json")
    output_path = os.path.join(ROOT, "vqa_dataset.json")  # overwrite in place

    with open(input_path) as f:
        dataset = json.load(f)

    # Distribution before
    before = Counter(q["answer"] for q in dataset)
    print("Before shuffle:", dict(sorted(before.items())))

    shuffled = [shuffle_question(q) for q in dataset]

    # Distribution after
    after = Counter(q["answer"] for q in shuffled)
    print("After  shuffle:", dict(sorted(after.items())))

    with open(output_path, "w") as f:
        json.dump(shuffled, f, indent=2, ensure_ascii=False)

    print(f"Done. {len(shuffled)} questions saved to {output_path}")


if __name__ == "__main__":
    main()
```

### Run it

```bash
cd ROOT && python shuffle_answers.py
```

### What to verify

- The "After shuffle" distribution should be roughly uniform across all labels that appear in the dataset (A/B/C/D and any others). Perfect uniformity is unlikely with small datasets — a ±5% spread across labels is acceptable.
- Spot-check 3–5 questions manually: confirm the correct answer text is still paired with the updated label.
- Option count per question is unchanged (2-option questions stay 2-option, etc.).

---

## Human checkpoints summary

| Step | What to review | Block until confirmed? |
|------|---------------|----------------------|
| Pre-step | TOPIC, TOPIC_INCLUDE, TOPIC_EXCLUDE lists | Yes |
| LLM Config | API URL, model name, concurrency | Yes |
| Step 0c | Filtering summary — correct cases kept? | Yes |
| Step 2b | Schema fields and values (TOPIC-scoped) | Yes |
| Step 3  | Question templates (TOPIC-scoped) | Yes |
| Step 4c | Answer pool normalization | Recommended |

---

## Implementation gotchas

Lessons learned from a real production run. Treat these as **mandatory**, not optional.

### A. LLM API parameters

**JSON mode is backend-dependent.** The `response_format={"type": "json_object"}` parameter is supported by OpenAI-compatible APIs but may cause errors on other backends (see gotcha K). The prompt already instructs the model to return JSON. Only add `response_format` if the user confirms support. Always use `robust_json_extract` (see Step 5b) to parse the response regardless.

**Thinking models need large `max_tokens`.** When calling a reasoning/thinking model, set `max_tokens >= 16384`. The model emits a long internal reasoning chain *before* the JSON; if `max_tokens` is too small, the JSON gets cut off and `json.loads` fails.

**Control reasoning cost.** Set `reasoning_effort = "medium"` (or `"low"`) to balance quality against speed and cost. `"high"` is rarely needed here.

### B. Robust JSON extraction

Never call `json.loads(response)` directly. Use `robust_json_extract` (see Step 5b) which finds the outermost `[` … `]` (or `{` … `}`) by position — this strips markdown fences, preamble text, and trailing commentary reliably.

### C. Pydantic validation for Type 2

After parsing JSON, validate each item with a Pydantic `MCQ` model (see Step 5b). This catches the case where the LLM returns a list of strings instead of a list of objects, or omits a required field like `cognitive_level`.

### D. Checkpoint every N records

LLM batch jobs over hundreds of reports can take hours. Implement a checkpoint that flushes results to `checkpoints/type2.jsonl` every 10 records and skips already-processed `report_id`s on restart. Without this, a network error at record 490 means restarting from zero.

### E. Data file responsibilities

Keep the two intermediate files strictly separate:

| File | Contents | Used by |
|------|----------|---------|
| `parsed_reports.jsonl` | Raw `findings` + `impression` text | Type 2 LLM prompt |
| `structured_reports.jsonl` | Extracted schema field values | Type 1 code generation |

Join them by `report_id` when needed — do not mix content between files.

### F. Dry run before every batch

Before running any LLM call at scale, run it on 3–5 records first. Print the raw response and the parsed/validated result. Only proceed to full batch after confirming the pipeline is correct. This applies to every step that calls an LLM (Steps 0b, 1, 4a, 5b).

### G. Environment isolation

Set up a virtual environment at the very start of the project (see "Environment setup" section). Use `uv` if available, otherwise standard `venv`. Pin `pydantic`, `requests`, and `tqdm` versions. Inconsistent Pydantic v1/v2 installs are a common silent failure source.

### H. image_id is dataset-specific

Do not hardcode field names like `accession_number` or `patient_mrn`. In Step 0a, observe the data and identify what field(s) uniquely link a report to its DICOM/image file. Carry that value through the pipeline as `image_id`. The actual field name and value format will differ by dataset.

### I. TOPIC filtering is mandatory

Every question in the final dataset must be relevant to the TOPIC established in the Pre-step. This is enforced at three levels:
1. **Schema induction (Step 2)** — the prompt constrains which features to extract
2. **Type 1 post-generation (Step 5a)** — source_field is checked against TOPIC_EXCLUDE
3. **Type 2 post-generation (Step 6)** — keyword-based relevance filter catches off-topic LLM output

Questions that fail the topic filter are never discarded silently — they are saved to separate backup files for potential future use.

### J. LLM backend must be explicitly configured

Never assume which LLM API to use. Do not use Claude Code's `Agent` tool as an LLM substitute for batch generation — it does not call the user's local inference server. Always ask the user for their API endpoint, model name, and concurrency preference in the "LLM Backend Configuration" step. Write a standalone Python script that calls the API via `requests` and runs with `ThreadPoolExecutor`. The `llm_config.json` file is the single source of truth for all LLM calls in the pipeline.

### K. Do not pass `response_format` unless confirmed

Some backends (e.g. vLLM with certain models) do not support the `response_format: {"type": "json_object"}` parameter and will return 400 or 500 errors. The prompt already instructs the model to return JSON. Only add `response_format` if the user explicitly confirms their backend supports it.

---

## File structure

The root folder is created in the Pre-step and named after the dataset (e.g. `liver_ct_vqa/`). **Everything** — data files, Python scripts, prompt text files, and the virtual environment — lives inside it.

```
<dataset_name>_vqa/          ← ROOT, created in Pre-step
├── .venv/                   # virtual environment (created in Pre-step)
├── llm_utils.py             # shared LLM API caller (LLM Config step)
├── generate_type2.py        # Type 2 batch generation script (Step 5b)
├── shuffle_answers.py       # Step 8: answer position shuffle
├── filtered_reports.jsonl   # Step 0b output
├── structured_reports.jsonl # Step 4a output
├── type1_{TOPIC}_only.json  # Step 5a topic-relevant questions
├── type1_non_{TOPIC}.json   # Step 5a off-topic backup
├── type2_all.json           # Step 5b output
├── type2_checkpoint.jsonl   # Step 5b resumable checkpoint
├── type2_off_topic.json     # Step 6 off-topic Type 2 backup
├── vqa_dataset.json         # Step 7 final output (topic-relevant only)
├── assets/
│   ├── llm_config.json       # LLM backend settings (LLM Config step)
│   ├── schema.json           # confirmed after Step 2 (TOPIC-scoped)
│   ├── answer_pool.json      # built in Step 4
│   ├── templates.py          # confirmed after Step 3 (written with Write tool)
│   └── output_schema.json    # output format contract
├── templates/
│   ├── type1_mcq.py          # Type 1 generation logic (written with Write tool)
│   ├── type2_prompt.txt      # Type 2 LLM prompt, TOPIC-scoped (written with Write tool)
│   └── quality_check_prompt.txt  (written with Write tool)
├── prompts/
│   ├── p0_tag.txt            # (written with Write tool)
│   ├── p1_parse.txt          # (written with Write tool)
│   ├── p2_schema.txt         # (written with Write tool)
│   └── p3_template.txt       # (written with Write tool)
├── checkpoints/
│   └── type2.jsonl           # legacy checkpoint location
└── examples/
    └── example_output.json   # 5–10 sample outputs for format reference
```

**Rule**: whenever the instructions say to create a Python script or text file, use the Write tool to write it to the correct path inside ROOT. Never create files in the current working directory outside ROOT.

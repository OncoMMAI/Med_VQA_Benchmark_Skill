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
   Step 0: Explore & filter
        │
        ▼
   Step 1: Parse reports
        │
        ▼
   Step 2: Induce schema        ← human review required
        │
        ▼
   Step 3: Generate question templates   ← human review required
        │
        ▼
   Step 4: Build answer pool
        │
        ├──────────────────────┐
        ▼                      ▼
   Step 5a: Type 1 MCQ    Step 5b: Type 2 MCQ
   (pure code)             (LLM per report)
        │                      │
        └──────────┬───────────┘
                   ▼
            Step 6: Quality filter
                   │
                   ▼
            Step 7: Export JSON
```

Steps 2 and 3 require a human to review and confirm before proceeding. Pause and show output to the user at these points.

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

### 0b. Tag each report

For each report, use the LLM to assign three tags. Send only the report text — not the image path or any PII fields you have already stripped.

Prompt template (`prompts/p0_tag.txt`):

```
You are a clinical NLP assistant. Read the following radiology report and return a JSON object with exactly these fields:

- cancer_tag: "yes" or "no" — is there evidence of malignancy?
- report_type: one of "screening", "pre-op", "follow-up", "other"
- cancer_type: the specific cancer type if identifiable, otherwise "N/A"

Return only valid JSON. No explanation.

Report:
{report_text}
```

Run this over all reports. Save results to `filtered_reports.jsonl`, one object per line:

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

### LLM extraction prompt (`prompts/p1_parse.txt`)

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

Output: append `parsed_findings`, `parsed_impression`, `parsed_notes` to each record in `filtered_reports.jsonl`.

---

## Step 2: Induce schema

**Goal**: Identify the clinical features that appear frequently enough across reports to form standardized questions.

This step requires **human review before proceeding**.

### 2a. Stratified sampling

For each `report_type` group, sample 30–50 parsed reports. Send only `parsed_findings` and `parsed_impression` to the LLM — not the full raw report.

Prompt (`prompts/p2_schema.txt`):

```
You are a clinical feature extraction expert. Below are {N} radiology report excerpts from {report_type} cases.

Identify the clinical features that appear frequently and consistently across these reports.
For each feature:
1. Give it a short snake_case field name
2. List all values it can take (be exhaustive but not redundant)
3. Mark whether it is binary (yes/no only) or multi-value

Only include features that a radiologist could determine by looking at the image alone — not features that require clinical history, lab results, or patient metadata.

Return a JSON schema object. Example format:
{
  "has_tumor": ["yes", "no"],
  "tumor_laterality": ["left", "right", "bilateral", "midline", "N/A"],
  "tumor_size_category": ["<1cm", "1-3cm", ">3cm", "N/A"]
}

Report excerpts:
{excerpts}
```

Run separately for each `report_type` group. Produce a draft `schema.json`:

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

**STOP. Show `schema.json` to the user.**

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

Send the confirmed schema to the LLM. Prompt (`prompts/p3_template.txt`):

```
You are a medical VQA question designer. For each field in the schema below, write a clear, natural question that a radiologist would ask when looking at a medical image.

Rules:
- The question must be answerable from the image alone
- Use radiological terminology appropriately
- For binary fields (only "yes"/"no" values), write a yes/no question
- For multi-value fields, write a "which" or "where" or "what" question
- Do not reference the report or any clinical history in the question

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

After approval, save to `assets/templates.py`:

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

Save structured results to `structured_reports.jsonl`.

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

with open("assets/answer_pool.json", "w") as f:
    json.dump(answer_pool, f, indent=2)
```

### 4c. Normalize

Review the pool for synonymous values (e.g. "left lobe of liver" vs "left hepatic lobe"). Use LLM or manual rules to merge them. Update `answer_pool.json`.

---

## Step 5a: Type 1 MCQ generation (pure code)

**No LLM calls in this step.** Load templates and answer pool, generate all questions programmatically.

Reference implementation (`templates/type1_mcq.py`):

```python
import json, random
rng = random.Random(42)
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

Prompt (`templates/type2_prompt.txt`):

```
You are an expert medical VQA question designer. Given the radiology report below, generate between 5 and 10 multiple-choice questions for evaluating a model's ability to interpret the corresponding medical image.

Rules:
1. VISUAL ANSWERABILITY: Every question must be answerable from the image alone. Do not ask about patient history, lab values, symptoms, or anything not visible in an image.
2. COGNITIVE DIVERSITY: Cover different levels —
   - Perception: what structures or findings are visible
   - Characterization: what are the properties of the finding (size, shape, margins)
   - Diagnosis: what is the most likely interpretation
3. ANSWER QUALITY: Each question has exactly 4 options (A/B/C/D), except yes/no questions which have 2 (A/B). The correct answer must be unambiguous. Distractors should be clinically plausible but clearly wrong given the report.
4. COUNT: Generate more questions for information-rich reports, fewer for simple ones.

Return a JSON array. Each element:
{
  "question": "...",
  "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
  "answer": "A",
  "cognitive_level": "perception" | "characterization" | "diagnosis"
}

Return only valid JSON. No explanation outside the array.

Report:
{parsed_findings}
{parsed_impression}
```

### Batch runner

```python
import json, time

def generate_type2_mcqs(filtered_reports, llm_client, prompt_template):
    questions = []
    qid = 0

    for report in filtered_reports:
        prompt = prompt_template.format(
            parsed_findings=report["parsed_findings"],
            parsed_impression=report["parsed_impression"]
        )

        for attempt in range(3):
            try:
                response = llm_client.complete(prompt)
                raw = response.strip()
                # Strip markdown fences if present
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                items = json.loads(raw)
                break
            except (json.JSONDecodeError, Exception) as e:
                if attempt == 2:
                    print(f"Failed for report {report['report_id']}: {e}")
                    items = []
                time.sleep(1)

        for item in items:
            item["question_id"] = f"q2_{qid:05d}"
            item["image_path"] = report["image_path"]
            item["modality"] = report.get("modality", "unknown")
            item["report_type"] = report["report_type"]
            item["question_type"] = "type2"
            item["source_field"] = None
            questions.append(item)
            qid += 1

    return questions
```

---

## Step 6: Quality filter

Run both question sets through these filters. Apply in order — stop at first failure.

Prompt (`templates/quality_check_prompt.txt`):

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
def code_quality_checks(question):
    # JSON completeness
    required = ["question_id", "image_path", "question", "options", "answer", "question_type"]
    for field in required:
        if field not in question or not question[field]:
            return False, f"missing field: {field}"

    # Option count
    n_opts = len(question["options"])
    if n_opts not in [2, 4]:
        return False, f"wrong option count: {n_opts}"

    # Answer label valid
    valid_labels = ["A", "B", "C", "D"][:n_opts]
    if question["answer"] not in valid_labels:
        return False, f"answer label out of range: {question['answer']}"

    return True, None
```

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

Save to `vqa_dataset.json`. Print a summary:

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

## Human checkpoints summary

| Step | What to review | Block until confirmed? |
|------|---------------|----------------------|
| Step 0c | Filtering summary — correct cases kept? | Yes |
| Step 2b | Schema fields and values | Yes |
| Step 3  | Question templates | Yes |
| Step 4c | Answer pool normalization | Recommended |

---

## File structure

```
skill/
├── SKILL.md
├── assets/
│   ├── schema.json           # confirmed after Step 2
│   ├── answer_pool.json      # built in Step 4
│   ├── templates.py          # confirmed after Step 3
│   └── output_schema.json    # output format contract
├── templates/
│   ├── type1_mcq.py          # Type 1 generation logic
│   ├── type2_prompt.txt      # Type 2 LLM prompt
│   └── quality_check_prompt.txt
├── prompts/
│   ├── p0_tag.txt
│   ├── p1_parse.txt
│   ├── p2_schema.txt
│   └── p3_template.txt
└── examples/
    └── example_output.json   # 5–10 sample outputs for format reference
```

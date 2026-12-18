# Medical Image VQA Benchmark Skill

[Archived study software · v2026.12.16](https://doi.org/10.5281/zenodo.25291861)

[![arXiv](https://img.shields.io/badge/arXiv-2606.02809-b31b1b.svg)](https://arxiv.org/abs/2606.02809)

A Claude Code Skill for generating Visual Question Answering (VQA) benchmark datasets from paired medical images and radiology reports. Models receive questions and choices with or without imaging montages. Source reports are withheld during evaluation.

The full pipeline specification lives in [`medical-image-vqa.md`](./medical-image-vqa.md).
![Pipeline overview](fig/pipeline.png)
---

## Reference implementation

Start with the [offline demo](implementation/README.md#offline-quick-start). The [workflow guide](implementation/README.md#workflow) connects the generation skill to each evaluation step.

| Task | Code and prompts |
|---|---|
| Generate questions from reports | [Pipelines](implementation/vqa_generation/pipelines) and [liver examples](implementation/datasets/README.md) |
| Check question quality | [Screening prompts](implementation/prompts/screening) and [review sampling](implementation/benchmark/review) |
| Compare image and blind responses | [Evaluation](implementation/benchmark/evaluation) |
| Test shortcuts, abstention and reproducibility | [Controls](implementation/benchmark/controls) and [analysis](implementation/benchmark/analysis) |

## What it does

Given a collection of radiology reports with associated images, the skill produces a structured MCQ dataset suitable for benchmarking medical image understanding models. Each report yields two kinds of questions:

- **Type 1 — structured template questions**: derived deterministically from a schema of high-frequency clinical features (pure code, no LLM at generation time).
- **Type 2 — free-form questions**: generated per report by an LLM, covering three cognitive levels — *perception*, *characterization*, and *diagnosis*.

The skill is **dataset-agnostic**: it samples and observes the data first, then adapts modality, organ, and report format. Nothing about the disease type or imaging modality is assumed in advance.

---

## Pipeline overview

```
Pre-step:    Sample reports, create ROOT folder, set TOPIC
LLM Config:  Configure API endpoint                  [human input]
Step 0:      Explore & filter (cancer_tag / report_type)
Step 1:      Parse reports (regex or LLM extraction of findings/impression)
Step 2:      Induce schema (TOPIC-scoped)            [human review]
Step 3:      Generate question templates (TOPIC-scoped) [human review]
Step 4:      Build answer pool
Step 5a:     Type 1 MCQ generation (pure code + TOPIC filter)
Step 5b:     Type 2 MCQ generation (LLM call per report)
Step 6:      Quality filter (visual answerability / uniqueness / TOPIC relevance)
Step 7:      Export final JSON
Step 8:      Shuffle answer positions (remove positional bias)
```

Human checkpoints: Pre-step (TOPIC lists), LLM Config, Step 0c (filter summary), Step 2b (schema), Step 3 (templates), Step 4c (answer pool normalization).

---

## Key design principles

- **Two global variables — `ROOT` and `TOPIC` — flow through the whole pipeline.** Every artifact (data, scripts, prompts, virtualenv) lives inside `ROOT/`. Every generated question must be relevant to `TOPIC` (e.g. `lung`, `liver`, `brain`).
- **TOPIC filtering is enforced at three levels**: schema-induction prompt → Type 1 `source_field` blacklist → Type 2 keyword safety net. Off-topic questions are saved to backup files, never silently discarded.
- **Dry run before every batch LLM call.** Always test on 3–5 records and verify JSON parsing before scaling up.
- **Resumable batches.** Step 5b checkpoints after every record; restarts skip already-processed `report_id`s.
- **Privacy.** Reports contain PHI. Confirm the LLM endpoint is approved for the data; prefer sending structured outputs over raw report text where possible.

---

## Output format

The final artifact is `ROOT/vqa_dataset.json`. Each entry looks like:

```json
{
  "question_id": "q2_00001",
  "image_path": "images/case_001.dcm",
  "image_id": "<dataset-specific identifier>",
  "modality": "CT",
  "report_type": "pre-op",
  "question": "Where is the primary tumor located?",
  "options": ["A. Left lobe of liver", "B. Right kidney", "C. Lung", "D. Pancreas"],
  "answer": "A",
  "question_type": "type2",
  "source_field": null,
  "cognitive_level": "perception"
}
```

---

## Runtime requirements

- Python 3 with `pydantic`, `requests`, `tqdm`
- Isolated virtualenv at `ROOT/.venv` — `uv` preferred, falls back to standard `venv`
- An OpenAI-compatible chat completions endpoint (vLLM / Ollama / OpenAI / etc.), configured in the LLM Config step

---

## Implementation gotchas (see skill doc §Implementation gotchas for full list)

- `response_format: {"type": "json_object"}` is **not universally supported**. Don't pass it unless the backend is confirmed; rely on `robust_json_extract` for parsing.
- Reasoning/thinking models need `max_tokens >= 16384`, otherwise the JSON gets truncated mid-output.
- `parsed_reports.jsonl` and `structured_reports.jsonl` have separate responsibilities — join by `report_id`, don't mix contents.
- `image_id` is dataset-specific. Never hardcode field names like `accession_number` or `patient_mrn`; identify the unique linking field in Step 0a.
- Do **not** use Claude Code's `Agent` tool as an LLM substitute for batch generation — it does not call the user's inference server.

---

## File layout

`ROOT` is created in the Pre-step and named after the dataset (e.g. `lung_ct_vqa/`, `liver_ct_vqa/`). Everything generated by the pipeline lives inside it:

```
<dataset>_vqa/
├── .venv/
├── llm_utils.py                 # shared API caller
├── generate_type2.py            # Step 5b batch runner
├── shuffle_answers.py           # Step 8
├── filtered_reports.jsonl       # Step 0b output
├── structured_reports.jsonl     # Step 4a output
├── type1_{TOPIC}_only.json      # Step 5a (topic-relevant)
├── type1_non_{TOPIC}.json       # Step 5a (off-topic backup)
├── type2_all.json               # Step 5b output
├── type2_off_topic.json         # Step 6 backup
├── vqa_dataset.json             # Step 7 final output
├── assets/                      # llm_config, schema, answer_pool, templates, output_schema
├── templates/                   # type1_mcq.py, type2_prompt.txt, quality_check_prompt.txt
├── prompts/                     # p0_tag, p1_parse, p2_schema, p3_template
├── checkpoints/
└── examples/
```


## Study scope

The five cohorts are liver CT, liver MRI, lung CT and two brain MRI cohorts. Pancreas CT appears in exploratory tools and examples only and was excluded from the five-cohort evaluation. See [liver workflow provenance](implementation/datasets/README.md) for CT and MRI prompt examples. The software is distributed under the [Apache License 2.0](LICENSE).

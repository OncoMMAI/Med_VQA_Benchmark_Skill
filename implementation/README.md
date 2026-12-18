# Oncology montage VQA reference implementation

This directory accompanies the generation skill. Use the synthetic example to check the installation before adapting the cohort-specific scripts. It runs without patient records, service credentials, model downloads or network requests. The model and image inputs in this example are stubs.

## Quick start

From this directory in an isolated Python 3.11 environment, run

```sh
python -m pip install -r requirements.txt
python -B smoke.py
python -B demo_generation.py
python -B -m pytest -q -p no:cacheprovider benchmark/scripts/test_round2_controls.py test_balancing.py test_revision.py test_paths.py
sha256sum -c SHA256SUMS
```

See [local configuration](#local-configuration) before running the scripts on your own data.

The example builds two structured questions, validates a mocked narrative response, constructs grids from numeric arrays, tests the five screening prompts and checks the scoring routines.

## Adapting the workflow

1. Keep reports, images, identifiers, model responses and temporary files in institutionally approved storage outside version control. Review local governance and configure a permitted model service before using actual studies. The historical runners include both local and hosted provider adapters. The offline test calls neither.
2. Start with the skill and the numbered brain MRI example. The default in the supplied llm_config.json is a loopback placeholder. Configure an authorized local endpoint and model, a separate absolute VQA_OUTPUT_DIR, and an input adapter for local report structure. The numbered scripts document the stages used in the study. The lung and combined scripts expect their own source formats. Replace site paths and unused provider settings before executing them.
3. Review the proposed schema and templates for visibility and ambiguity before generating questions. Build an answer pool only from local data. Keep locally generated schemas, templates, answer pools and all case-linked files private. The synthetic demo bypasses clinical approval and uses a fixed mock schema.
4. Use the image preparation functions for the intended modality. The liver CT preparation script additionally requires a local TotalSegmentator installation. The liver MRI loader expects previously rendered slices. For screening, send one question per request with the reference and available series. Exclude risk scores 3–4 and items lacking the required images.
5. Use the standard and blind runners with matched question IDs. A blind request carries no image. The control protocols vary image identity, tile order, available text and abstention. Invalid outputs count as incorrect in the primary analysis.
6. Supply local manifests and paired predictions. Adapt the control panel sizes and cohort registry to your inputs.

The review helpers in `paper/radiologist_review` cover sampling, matching and screening. The private web application and its database are excluded.

## Analysis map

| Analysis | Entry points in benchmark/scripts |
|---|---|
| Eligibility, screening and reader sample | revision_filter_risk_full.py, round2_data.py |
| Main estimates, paired tests, shortcuts, cohort comparisons | round2_stats.py, analyze_type1_empirical_prior.py, compare_brain_cohorts.py |
| Control arms, replacement and permutation | run_revision_control_panels.py, round2_controls.py, round2_panels.py |
| Within-question pairs, balanced accuracy and length | round2_repeated.py, round2_extensions.py, round2_new_tables.py |
| Numerical comparison with the study documents | round2_check.py, round2_verify.py |

The analysis inputs include a table of eligible questions (cohort, patient key, item key, answer position, grouped template and eligibility), a long prediction table (item key, model, arm, validity and correctness) and paired control scores. No clinical data, patient-linked outputs, reader database, original manuscripts or service credentials are distributed. Reference scripts preserve historical cohort assumptions. A local synthetic test checks selected components and cannot reproduce the study estimates.

## Interpreting the generation and repeat examples

The ten-stage demo starts with one invented record. It simulates model replies and approval of a toy field and question template. It runs the numbered Python stages in temporary storage and checks that shuffling preserves the correct option content. Real schemas and templates require human review. In the brain implementation, the final item check sees the question, choices and designated answer only. It does not independently verify the report or assess image pixels. Audit its decisions before reuse, including its historical fallback when parsing fails.

The original-order repeat uses round2_retest.py and round2_retest_stats.py with a frozen panel and locally configured service. The repetition measures changes in correctness on the same anchors. The control scripts require private inputs and institutional approval for model calls. The demo and regression tests do not invoke these services.

## Construction
Start with vqa_generation/skill/SKILL.md. Cohort implementations supply schema, template, extraction, question-writing and report-check instructions. The brain and combined pipeline prompts are in their prompts and templates directories. See the [liver CT and MRI examples](datasets/README.md). Runtime assets including answer pools must be generated locally. The five complete screening instructions are in prompts/screening. The per-question request builder is revision_filter_full.py and the risk scoring entry point is revision_filter_risk_full.py. No original reports, patient examples, generated items or completions are included.

## Evaluation
See benchmark/config for system prompt settings. The image and blind entry points are benchmark_vqa.py and benchmark_vqa_blind.py. build_system_message, build_user_prompt and parse_llm_output define the main protocol. Completion runners are run_type1_full_local.py and run_type1_full_online.py. The latter also handles Type 2. For direct, options-only, prose, abstention and stem-only protocols start with run_revision_control_panels.py, request_messages, call and score and follow imports into the control and refusal modules. settings.json lists short model aliases. Prepare panels with prepare_revision_control_panels.py. Create artifacts/round2 before running round2_controls.py prepare, then pass a model label and concurrency to round2_controls.py. The two cloud models require explicit institutional authorization.

## Analysis
Scripts under benchmark/scripts expect the restricted local dataset registry, manifests, panel definitions and prediction files. Reconstruct the principal estimates with analyze_revision_screening.py, analyze_type1_empirical_prior.py and compare_brain_cohorts.py. round2_data.py links item records, followed by round2_stats.py and round2_panels.py. round2_check.py checks the tables against a local working manuscript and estimates reader agreement. The scripts document the analysis, not a public replication dataset. The rating database, original Word documents and institutional paths are excluded.

## Local configuration

Run from `implementation/` using a POSIX shell. Copy the example once and edit the local copy. Source it from this directory in each new shell. Existing environment variables take precedence over the example defaults.

```sh
cp -n local.env.example local.env
. ./local.env
python benchmark/benchmark_vqa.py benchmark/config/liver_ct/config_liver_ct_gemma4_general.yaml --prepare-only --limit-cases 2
python benchmark/benchmark_vqa_blind.py benchmark/config/liver_ct/config_liver_ct_gemma4_general.yaml --prepare-only --limit-cases 2
```

The two preparation commands require your own input files. Standard and blind outputs use separate folders. The YAML paths beginning with `../datasets/` and `../artifacts/` resolve under the configured roots. Other custom paths are left as supplied. Use absolute paths for overrides. Set `VQA_IMAGE_ROOT` for relative image paths and optionally `VQA_OLD_IMAGE_ROOT` to remap an old mount. Code, templates and prompts stay in this checkout.

Keep `local.env` private. Supply secrets such as `AZURE_API_KEY`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `VQA_API_KEY` through your shell or secret manager. The Azure adapter requires the resource endpoint. Model aliases are placeholders. Replace them locally with the deployment names accepted by your service. The optional vLLM base URL overrides port selection, so leave it unset when using multiple local servers.

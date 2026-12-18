# Medical image VQA workflow

Use the [generation skill](../medical-image-vqa.md) to construct structured and narrative-derived questions from paired images and reports. The evaluation code compares answers to the same questions with images and without images. Reports provide reference information and are withheld from the answering model.

## Offline quick start

Run from `implementation/` with Python 3.11 in an isolated environment. These checks use synthetic inputs and require no model service.

```sh
python -m pip install -r requirements.txt
python -B demo_generation.py
python -B smoke.py
python -B -m pytest -q -p no:cacheprovider
sha256sum -c SHA256SUMS
```

The demo walks through ten generation stages with simulated responses. The smoke test checks question construction, prompt consistency, image grids, scoring and paired comparisons.

## Workflow

| Step | Entry points | Inputs and outputs |
|---|---|---|
| 1. Generate | [Generation pipelines](vqa_generation/pipelines) and [liver examples](datasets/README.md) | Supply local image–report pairs. Review the schema and templates before generating questions. |
| 2. Review | [Sampling](benchmark/review/sampling.py) and [reader agreement](benchmark/analysis/reader_agreement.py) | Select cases and compare paired ratings. The reader database and web service remain private. |
| 3. Screen | [Screening](benchmark/screening), [quality instructions](prompts/quality) and [cohort prompts](prompts/screening) | Check the question, choices, reference and supplied series metadata for each item. Save keyed decisions. |
| 4. Evaluate | [Image](benchmark/benchmark_vqa.py), [blind](benchmark/benchmark_vqa_blind.py) and [paired evaluation](benchmark/evaluation) | Keep the question, reference and choice order fixed. The blind request omits images. |
| 5. Run controls | [Panel construction](benchmark/controls/prepare_panels.py), [response protocols](benchmark/controls/evaluate_controls.py) and [image controls](benchmark/controls/image_controls.py) | Match panel IDs across conditions. Compare replacement images, tile order, text inputs and abstention. |
| 6. Analyze | [Statistical analysis](benchmark/analysis) | Join by item key, check coverage and calculate paired differences and uncertainty. |

The examples require locally prepared manifests and matching cohort labels. The control panel scripts assume five cohorts and 100 anchors per cohort. Adapt those assumptions together when using another design. No clinical images, reports, prediction files or credentials are bundled.

## Running modules

Run packaged commands from this directory. For example, inspect the control options without starting inference.

```sh
python -m benchmark.controls.evaluate_controls --help
python -m benchmark.evaluation.provider_evaluation --help
```

For the primary comparison use the two preparation commands below, inspect the prepared item IDs, then run the same commands without `--prepare-only --limit-cases 2` on authorized inputs. Live runs can incur charges. The CT grid builder additionally uses TotalSegmentator.

### Analysis guide

- [Assemble items](benchmark/analysis/assemble_items.py) joins eligible questions, local reader ratings and model predictions. [Paired statistics](benchmark/analysis/paired_statistics.py) uses those tables.
- [Answer priors](benchmark/analysis/answer_priors.py), [repeated questions](benchmark/analysis/repeated_questions.py) and [answer balance](benchmark/analysis/answer_balance.py) examine shortcuts and variation within templates.
- [Repeat evaluation](benchmark/controls/evaluate_reproducibility.py) and [repeat analysis](benchmark/analysis/reproducibility.py) separate repeat variability from tile permutation. The example targets the GPT-5.2 alias.
- [Control figures](benchmark/analysis/control_figures.py) and [supplementary tables](benchmark/analysis/supplementary_tables.py) use the analysis outputs.

### Operations and validation

[Operations](benchmark/operations) contains input audits, checkpoint handling and alignment of existing predictions. Preserve the source and reuse flags when combining results. Never merge unmatched options or substitute a different model under the same alias. The panel evaluator checks manifest hashes and uses stable request IDs. Failed requests stay separate from scored responses.

Run these checks from this directory after preparing the corresponding inputs. Neither command calls a model.

- `python -m benchmark.operations.align_control_results --check-only` checks the options-only source predictions against the prepared requests. Missing or failed requests still need predictions. Invalid model answers count as completed responses.
- `python -m benchmark.controls.evaluate_controls --coverage` checks both prepared panels, using any aligned predictions and the local checkpoint. Inspect `coverage.csv` for per-condition counts. The console counts shared requests once. An absent predictions file contributes no reused responses.

For an older run, copy the matching panels, aligned predictions and checkpoint into the current input and output locations before checking coverage. The evaluator recognizes older request IDs in `control_completion/results.sqlite3` and rejects mixed or unknown IDs. Verify the original model and inputs separately because older IDs cannot establish them. New runs bind the checkpoint to the panel, protocol and configured deployments.

Access denials stop queued work and block automatic retries. After restoring access, use `--retry-authorized --include-images --allow-api-images` only for authorized API image requests. Add `--single-request` to check one previously denied direct image request.

[Document validation](benchmark/validation) is optional. It checks local Word tables and tracked edits against computed values. Set `VQA_DOCUMENT_DIR` to the source folder, put edited files in a sibling folder named `edited` and set `VQA_EDIT_AUTHOR` locally. Adapt document selectors to your own tables.

## Randomness

The default seed for sampling, option order, image controls and statistical resampling is **42**. Independent cohorts use separate draws from the same root seed. Tile permutations also depend on the item ID so that worker scheduling does not change them. These settings do not control remote model decoding.

The default applies to new runs. Choose a fresh `VQA_ARTIFACTS_DIR` when switching seeds. Keep the original code, manifests and predictions together to reproduce an earlier analysis. Changing a seed can change selected items, permutations and confidence intervals.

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

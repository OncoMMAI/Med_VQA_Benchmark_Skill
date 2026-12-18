# Liver CT and MRI examples

Run from this directory with Python 3.10 or later. Use de-identified inputs and keep generated files private.

```sh
python liver_ct/preparation/build_liver_ct_requests.py ct.csv > ct_requests.jsonl
python liver_mri/preparation/build_liver_mri_requests.py mri.csv > mri_requests.jsonl
```

Each builder groups lesion rows by `Encrypted Accession Number`. Repeat the same `Findings` and `Impression` for each row of an examination. Both scripts write one request per examination without calling a model.

- CT combines the [system prompt](liver_ct/preparation/system_prompt.txt), [question templates](liver_ct/preparation/conversation_prompts_liver_ct.py) and [output schema](liver_ct/preparation/output_schema.json).
- MRI extracts the liver section and uses [MRI prompts and templates](liver_mri/preparation/conversation_prompts_liver_mri.py) to select questions appropriate to the contrast agent.

For image preparation, see the [CT grid builder](liver_ct/preparation/ct_volume_to_6x6_grid.py) and [MRI phase renderer](liver_mri/preparation/extract_phase_pngs.py). The MRI renderer accepts a selected phase and an output directory.

```sh
python liver_mri/preparation/extract_phase_pngs.py phase.nii.gz slices
```

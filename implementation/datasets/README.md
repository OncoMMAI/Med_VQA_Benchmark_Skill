# Liver workflow examples

## Liver CT

From `liver_ct/preparation`, run `python build_archived_requests.py cases.csv > requests.jsonl` to prepare requests offline.

The offline builder combines the instructions in `liver_ct/preparation/archived_system_prompt.txt` with the JSON returned by `build_user_prompt` in `conversation_prompts_liver_ct.py`, replacing the output_schema member with `archived_output_schema.json`. The separate `build_liver_ct_requests.py` is an Azure runner with a different system message and payload. Its environment variables are AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT and AZURE_API_KEY. Use only an authorized service with appropriate local governance. No deployment or credential is bundled.

## Liver MRI

Run these commands from `liver_mri/preparation` with Python 3.10 or later. Use only de-identified inputs and keep reports, requests and images private.

```sh
python build_liver_mri_requests.py cases.csv > requests.jsonl
python -m pip install nibabel numpy Pillow
python extract_phase_pngs.py phase.nii.gz ../images/rendered/001/PVP
```

The offline builder uses the recovered [prompts](liver_mri/preparation/conversation_prompts_liver_mri.py), 20 universal questions, 18 case-specific templates and the original response schema. Supply one row per lesion with `Encrypted Accession Number`, `Findings` and `Impression`. The builder extracts the `Liver:` section of Findings and retains the impression. See `row_to_lesion_obj` for optional fields. Each line contains messages and a response format for one examination. Choose an authorized model separately. The script makes no network calls.

Supply one selected phase per volume. For 4D input the renderer uses the first volume. It reorients the volume to canonical axes, scales intensities between the 1st and 99.5th percentiles and saves 36 evenly sampled axial slices as grayscale PNGs. See `convert_liver_mri.py` for the expected model output and image paths. Use `conversation_prompts_liver_mri.py` for generation. The separate `example_prompt.py` is a simplified alternative.

Use study-local storage for inputs and outputs. Never commit data. The study paired original and blind responses by case, question, answer key and ordered options. Use the same ordered options for all conditions.

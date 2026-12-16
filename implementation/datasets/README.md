# Liver workflow provenance

The CT archive used the instructions in `liver_ct/preparation/archived_system_prompt.txt` with the JSON returned by `build_user_prompt` in `conversation_prompts_liver_ct.py`, replacing the output_schema member with `archived_output_schema.json`. These static instructions and JSON structure were checked against the saved request archive. The separate `build_liver_ct_requests.py` is a later Azure runner with a different system message and payload. Its environment variables are AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT and AZURE_API_KEY. Use only an authorized service with appropriate local governance. No deployment or credential is bundled.

For MRI, `liver_mri/preparation/convert_liver_mri.py` contains the 20 original templates, option mapping and conversion routines. The input slices were supplied as percentile-normalized grayscale images. The original rendering code, percentile cutoffs and initial generation prompt are unavailable. `example_prompt.py` is a reconstructed example for new work. It is not evidence of the historical prompt.

Use study-local storage for inputs and outputs. Never commit data. The study paired original and blind responses by case, question, answer key and ordered options. Use the same ordered options for all conditions.

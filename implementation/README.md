# Question generation examples

Run the workflow with synthetic inputs and simulated replies from this directory using Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
python demo_generation.py
```

- [Skill](../medical-image-vqa.md) describes how to turn reports into questions.
- [Generation pipelines](vqa_generation/pipelines) illustrate report parsing, template construction and question generation.
- [Liver examples](datasets/README.md) build requests offline and prepare images.
- [Screening prompts](prompts/screening) check whether the supplied information supports each question.

For live generation, select an authorized chat completions service locally using `VQA_API_URL` and `VQA_LLM_MODEL`. The optional `VQA_API_KEY` and `VQA_LLM_MAX_WORKERS` are read from the environment. Keep inputs, credentials and outputs private.

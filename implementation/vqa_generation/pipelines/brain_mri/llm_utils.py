import os

import requests


def call_llm(prompt: str, timeout: int = 180) -> str:
    """Use the locally selected chat completion service."""
    headers = {}
    if key := os.getenv("VQA_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    response = requests.post(
        os.environ["VQA_API_URL"],
        headers=headers,
        json={
            "model": os.environ["VQA_LLM_MODEL"],
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]

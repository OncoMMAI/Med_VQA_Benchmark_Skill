import json
import os
import requests

_config = None
_azure_client = None


def _load_config():
    global _config
    if _config is None:
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "llm_config.json")
        with open(config_path) as f:
            _config = json.load(f)
    return _config


def _provider():
    """Backend selection. Env overrides the committed config so a run can target
    a different LLM (e.g. Azure gpt-5.2) without editing llm_config.json."""
    return os.environ.get("VQA_LLM_PROVIDER", _load_config().get("provider", "openai_compatible"))


def _get_azure_client():
    """Lazily build an AzureOpenAI client (gpt-5.x reasoning models)."""
    global _azure_client
    if _azure_client is None:
        from openai import AzureOpenAI
        model = os.environ.get("VQA_LLM_MODEL", "gpt-5.2-2025-12-11")
        key_env = os.environ.get("VQA_AZURE_KEY_ENV", "AZURE_API_KEY")
        api_version = os.environ.get("VQA_AZURE_API_VERSION", "2024-12-01-preview")
        endpoint = os.environ.get(
            "VQA_AZURE_ENDPOINT",
            f"https://institution.example/general/openai/deployments/"
            f"{model}/chat/completions?api-version=2024-02-01",
        )
        _azure_client = (
            AzureOpenAI(api_key=os.environ[key_env], api_version=api_version,
                        azure_endpoint=endpoint),
            model,
        )
    return _azure_client


def call_llm(prompt: str, temperature: float = 0.7, timeout: int = 180) -> str:
    """Return the LLM message content as a string.

    provider == "azure": use the AzureOpenAI SDK against a gpt-5.x reasoning
    deployment (no temperature; uses max_completion_tokens). Otherwise POST to
    an OpenAI-compatible /chat/completions endpoint (local vLLM, etc.)."""
    if _provider() == "azure":
        client, model = _get_azure_client()
        max_tokens = int(os.environ.get("VQA_LLM_MAX_TOKENS", "8192"))
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=max_tokens,
            timeout=timeout,
        )
        return resp.choices[0].message.content or ""

    cfg = _load_config()
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"

    # Env overrides let a run target a different OpenAI-compatible server /
    # served-model-name (e.g. local vLLM qwen3.6-27b) without editing the
    # committed llm_config.json.
    api_url = os.environ.get("VQA_OPENAI_URL", cfg["api_url"])
    model_name = os.environ.get("VQA_OPENAI_MODEL", cfg["model_name"])
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    # Reasoning models (e.g. Qwen3): disabling the thinking trace makes
    # structured extraction ~10x faster with no quality loss. Opt-in via env.
    if os.environ.get("VQA_DISABLE_THINKING") == "1":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    max_tokens = os.environ.get("VQA_OPENAI_MAX_TOKENS")
    if max_tokens:
        payload["max_tokens"] = int(max_tokens)
    resp = requests.post(api_url, json=payload, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]

"""Azure OpenAI backend for the VQA pipeline. Drop-in replacement for the local vLLM version."""
import json
import os
import time
import threading
from openai import AzureOpenAI, RateLimitError, APIConnectionError, APITimeoutError

_config = None
_client = None
_semaphore = None
_lock = threading.Lock()


def _load_config():
    global _config, _client, _semaphore
    if _semaphore is None:
        with _lock:
            if _semaphore is None:
                config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "assets", "llm_config.json")
                with open(config_path) as f:
                    cfg = json.load(f)
                api_key = os.environ.get(cfg.get("api_key_env", "AZURE_API_KEY"))
                if not api_key:
                    raise RuntimeError(f"env var {cfg.get('api_key_env')} not set")
                _client = AzureOpenAI(
                    api_key=api_key,
                    api_version=os.getenv("VQA_AZURE_API_VERSION", "2024-12-01-preview"),
                    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                )
                # Set _config LAST so other threads only see it after _client/_semaphore
                _semaphore = threading.Semaphore(cfg.get("max_workers", 8))
                _config = cfg
    return _config


def call_llm(prompt: str, temperature: float = 0.7, timeout: int = 180) -> str:
    """Call Azure OpenAI gpt-5.2. Same signature as the prior vLLM version.

    Note: temperature is accepted for compatibility but not passed — gpt-5.2 reasoning
    models reject the parameter. timeout is enforced via openai SDK's default behavior.
    """
    cfg = _load_config()
    model = os.getenv("VQA_LLM_MODEL", cfg["model_name"])
    max_tokens = cfg.get("max_completion_tokens", 16384)

    last_err = None
    for attempt in range(3):
        try:
            with _semaphore:
                resp = _client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=max_tokens,
                )
            return resp.choices[0].message.content or ""
        except (RateLimitError, APIConnectionError, APITimeoutError) as e:
            last_err = e
            backoff = 2 ** (attempt + 1)
            time.sleep(backoff)
        except Exception as e:
            # Non-transient — re-raise immediately
            raise
    raise last_err

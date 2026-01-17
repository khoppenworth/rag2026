import requests
from .config import settings


def llm_chat(messages: list[dict], temperature: float = 0.2, max_tokens: int = 700) -> str:
    """Call an OpenAI-compatible /v1/chat/completions endpoint."""
    url = f"{settings.llm_base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": settings.llm_model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    r = requests.post(url, json=payload, timeout=180)
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"]

"""Translation module: Google Translate + Ollama-compatible API."""

import requests


# ---------------------------------------------------------------------------
# Google Translate (via googletrans library)
# ---------------------------------------------------------------------------

class GoogleTranslator:
    def translate(self, text: str, src: str = "auto", dest: str = "en") -> str:
        from deep_translator import GoogleTranslator as _GT
        return _GT(source=src, target=dest).translate(text)


# ---------------------------------------------------------------------------
# Ollama / OpenAI-compatible API translator
# ---------------------------------------------------------------------------

class OllamaTranslator:
    """Translate text using a local Ollama (or any OpenAI-compatible) API."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen2.5:7b"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def translate(self, text: str, src: str = "auto", dest: str = "en") -> str:
        src_label = "the source language" if src == "auto" else src
        prompt = (
            f"Translate the following text from {src_label} to {dest}. "
            f"Output ONLY the translated text, nothing else.\n\n{text}"
        )

        # Try Ollama native /api/chat first
        try:
            return self._ollama_chat(prompt)
        except Exception:
            pass

        # Fallback to OpenAI-compatible /v1/chat/completions
        return self._openai_chat(prompt)

    def _ollama_chat(self, prompt: str) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"].strip()

    def _openai_chat(self, prompt: str) -> str:
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        }
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

LANG_NAMES = {
    "zh-cn": "Chinese (Simplified)", "zh-tw": "Chinese (Traditional)",
    "en": "English", "ja": "Japanese", "ko": "Korean",
    "fr": "French", "de": "German", "es": "Spanish",
    "ru": "Russian", "pt": "Portuguese", "ar": "Arabic",
    "it": "Italian", "th": "Thai", "vi": "Vietnamese",
}


def create_translator(backend: str = "google", **kwargs):
    """Create a translator instance.

    Args:
        backend: "google" or "ollama"
        **kwargs: For ollama: base_url, model
    """
    if backend == "ollama":
        return OllamaTranslator(
            base_url=kwargs.get("base_url", "http://localhost:11434"),
            model=kwargs.get("model", "qwen2.5:7b"),
        )
    return GoogleTranslator()

try:
    # Newer versions (langchain-ollama)
    from langchain_ollama import OllamaLLM as Ollama
except ImportError:
    # Fallback to older community version
    from langchain_community.llms import Ollama

from app.config import settings

_llm = None


def get_llm():
    """Get or create Ollama LLM instance (non‑chat version)."""
    global _llm
    if _llm is not None:
        return _llm

    _llm = Ollama(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        temperature=settings.ollama_temperature,
        num_ctx=settings.ollama_num_ctx,
    )
    return _llm

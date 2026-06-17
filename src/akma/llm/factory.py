"""Select a chat model: OpenAI ChatGPT when configured, else offline fallback."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from ..config import Settings, get_settings
from .fallback import ExtractiveFallbackLLM


def build_llm(settings: Settings | None = None) -> BaseChatModel:
    settings = settings or get_settings()

    if settings.llm_provider.lower() == "openai":
        # Requires `pip install langchain-openai` and OPENAI_API_KEY.
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
        )

    return ExtractiveFallbackLLM()

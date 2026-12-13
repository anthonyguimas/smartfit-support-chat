"""Factory for the Gemini chat models used by the agents."""

from collections.abc import Sequence

from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

from smartfit_support.config import get_settings


class MissingApiKeyError(RuntimeError):
    pass


def create_chat_model(model_name: str) -> ChatGoogleGenerativeAI:
    settings = get_settings()
    if settings.gemini_api_key is None:
        raise MissingApiKeyError(
            "GEMINI_API_KEY não configurada. Crie o arquivo .env a partir do .env.example."
        )
    extra = {} if settings.thinking_level is None else {"thinking_level": settings.thinking_level}
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=settings.gemini_api_key,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        **extra,
    )


def create_chat_models(model_names: Sequence[str]) -> list[ChatGoogleGenerativeAI]:
    if not model_names:
        raise ValueError("Informe ao menos um modelo.")
    return [create_chat_model(name) for name in model_names]


def with_fallbacks(runnables: Sequence[Runnable]) -> Runnable:
    """Use the first runnable and fall back to the next ones, in order, when it fails."""
    primary, *fallbacks = runnables
    return primary.with_fallbacks(fallbacks) if fallbacks else primary

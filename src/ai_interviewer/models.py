import os
from langchain_core.language_models.chat_models import BaseChatModel
from ai_interviewer.config import settings
from ai_interviewer.budget import usage_handler

FAST_ROLES = {"profiler", "generator"}  # skip reasoning where waiting hurts most

def model_name_for(role: str) -> str:
    return os.getenv(f"MODEL_{role.upper()}") or settings.DEFAULT_MODEL


def get_chat_model(
    role: str, temperature: float = 0.0, max_tokens: int | None = None
) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model_name_for(role),
        base_url=settings.OPENROUTER_BASE_URL,
        api_key=settings.require_api_key(),
        temperature=temperature,
        timeout=settings.CHAT_TIMEOUT_SECONDS,
        max_retries=2,
        default_headers={"HTTP-Referer": settings.APP_URL, "X-Title": settings.APP_NAME},
        max_tokens=max_tokens,
        callbacks=[usage_handler(role, model_name_for(role))],
        extra_body={"reasoning": {"enabled": False}} if role in FAST_ROLES else None,
    )

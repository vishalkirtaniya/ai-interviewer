import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache

from langchain_core.callbacks import BaseCallbackHandler

from ai_interviewer.config import settings
from ai_interviewer.store import Store

log = logging.getLogger(__name__)
UNSCOPED = "unscoped"


@dataclass(frozen=True)
class Scope:
    scope_id: str
    max_calls: int | None
    max_tokens: int | None


_current: ContextVar[Scope | None] = ContextVar("llm_budget_scope", default=None)


@contextmanager
def budget_scope(
    scope_id: str, max_calls: int | None = None, max_tokens: int | None = None
) -> Iterator[Scope]:
    scope = Scope(scope_id, max_calls, max_tokens)
    token = _current.set(scope)
    try:
        yield scope
    finally:
        _current.reset(token)


def round_scope(round_id: str):
    return budget_scope(round_id, settings.ROUND_CALL_BUDGET, settings.ROUND_TOKEN_BUDGET)


@lru_cache(maxsize=1)
def default_store() -> Store:
    return Store()


def _estimate(chars: int) -> int:
    return max(1, chars // settings.CHARS_PER_TOKEN)


def _provider_usage(response) -> tuple[int, int] | None:
    for generations in response.generations:
        for g in generations:
            meta = getattr(getattr(g, "message", None), "usage_metadata", None)
            if meta and meta.get("input_tokens") is not None:
                return meta["input_tokens"], meta.get("output_tokens") or 0
    raw = (response.llm_output or {}).get("token_usage") or {}
    if raw.get("prompt_tokens") is not None:
        return raw["prompt_tokens"], raw.get("completion_tokens") or 0
    return None


class UsageHandler(BaseCallbackHandler):
    raise_error = True
    run_online = True

    def __init__(self, store: Store, role: str, model: str):
        self._store, self.role, self.model = store, role, model
        self._open: dict = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        scope = _current.get()
        if scope is None:
            log.warning("LLM call by '%s' made outside a budget scope; not limited", self.role)
            scope = Scope(UNSCOPED, None, None)
        chars = sum(len(str(m.content)) for batch in messages for m in batch)
        estimate = _estimate(chars)
        call_id = self._store.begin_call(
            scope.scope_id, self.role, self.model, estimate, scope.max_calls, scope.max_tokens
        )
        self._open[run_id] = (call_id, time.perf_counter(), estimate)

    def on_llm_end(self, response, *, run_id, **kwargs):
        call_id, started, estimate = self._open.pop(run_id)
        real = _provider_usage(response)
        if real:
            prompt, reply, estimated = real[0], real[1], False
        else:
            text = "".join(g.text for generations in response.generations for g in generations)
            prompt, reply, estimated = estimate, _estimate(len(text)), True
        self._store.end_call(call_id, True, _ms(started), prompt, reply, estimated)

    def on_llm_error(self, error, *, run_id, **kwargs):
        opened = self._open.pop(run_id, None)
        if opened:
            call_id, started, estimate = opened
            self._store.end_call(call_id, False, _ms(started), estimate, 0, True)


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def usage_handler(role: str, model: str, store: Store | None = None) -> UsageHandler:
    return UsageHandler(store or default_store(), role, model)

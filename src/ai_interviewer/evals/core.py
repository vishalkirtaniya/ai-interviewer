"""Eval records and a collector. Recording must never break an interview."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar

log = logging.getLogger(__name__)
_records: ContextVar[list | None] = ContextVar("eval_records", default=None)


def check(name: str, passed, detail: str = "", severity: str = "error") -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail, "severity": severity}


def make_record(stage: str, checks: list[dict], subject: str = "", metrics=None) -> dict:
    failed = [c for c in checks if not c["passed"]]
    status = "pass"
    if failed:
        status = "fail" if any(c["severity"] == "error" for c in failed) else "warn"
    return {
        "stage": stage,
        "subject": subject,
        "status": status,
        "score": (len(checks) - len(failed)) / len(checks) if checks else 1.0,
        "checks": checks,
        "metrics": metrics or {},
    }


def emit(stage: str, build, subject: str = "") -> None:
    """build() -> (checks, metrics). A no-op unless someone is collecting."""
    bucket = _records.get()
    if bucket is None:
        return
    try:
        checks, metrics = build()
        bucket.append(make_record(stage, checks, subject, metrics))
    except Exception:
        log.warning("eval for stage '%s' crashed", stage, exc_info=True)


@contextmanager
def collecting(store, scope):
    """Gather records emitted inside the block and save them under scope, even on failure.

    scope may be a string, or a callable for an ID that only exists once the block has run.
    """
    bucket: list[dict] = []
    token = _records.set(bucket)
    try:
        yield bucket
    finally:
        _records.reset(token)
        try:
            key = scope() if callable(scope) else scope
            if key and bucket:
                store.save_evals(key, bucket)
        except Exception:
            log.warning("could not save eval records", exc_info=True)

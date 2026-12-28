"""Logging setup and a @log_call decorator for seeing what the backend is doing."""

import functools
import inspect
import logging
import os
import time
import uuid
from contextvars import ContextVar

# set per HTTP request, so all the lines from one request share an ID
request_id: ContextVar[str] = ContextVar("request_id", default="-")


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


def setup_logging() -> None:
    """Send everything under ai_interviewer.* to the terminal. LOG_LEVEL=DEBUG shows more."""
    logger = logging.getLogger("ai_interviewer")
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    if logger.handlers:  # already set up
        return
    handler = logging.StreamHandler()
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s", "%H:%M:%S"
        )
    )
    logger.addHandler(handler)


def log_call(func):
    """Log when a function starts, how long it takes and whether it fails.

    Arguments and return values are deliberately not logged: they can hold
    passwords, session tokens or a candidate's answers.
    """
    logger = logging.getLogger(func.__module__)
    name = func.__qualname__

    def done(start: float) -> None:
        logger.info("done   %s (%.2fs)", name, time.perf_counter() - start)

    def failed(start: float, exc: Exception) -> None:
        logger.error(
            "failed %s (%.2fs): %s: %s",
            name,
            time.perf_counter() - start,
            type(exc).__name__,
            str(exc)[:300],
        )
        logger.debug("traceback for %s", name, exc_info=True)

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            logger.info("start  %s", name)
            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
            except Exception as exc:
                failed(start, exc)
                raise
            done(start)
            return result

        return async_wrapper

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger.info("start  %s", name)
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
        except Exception as exc:
            failed(start, exc)
            raise
        done(start)
        return result

    return wrapper


def new_request_id() -> str:
    return uuid.uuid4().hex[:8]
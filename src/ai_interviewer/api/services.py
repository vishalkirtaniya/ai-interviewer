import threading
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Request

from ai_interviewer.config import settings
from ai_interviewer.evals import checks as eval_checks
from ai_interviewer.evals.core import emit
from ai_interviewer.graph import (
    InterviewRunner,
    make_checkpointer,
)
from ai_interviewer.profiler import ProfilerResult
from ai_interviewer.schemas import JobProfile, QuestionBankDraft
from ai_interviewer.store import Store
from ai_interviewer.tts import Voice, default_voice
from ai_interviewer.logging_utils import log_call


class LockPool:
    """
    One lock per round to prevent concurrent submissions.
    """

    def __init__(self):
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._guard = threading.Lock()

    @contextmanager
    def hold(self, key: str):
        with self._guard:
            lock = self._locks[key]

        with lock:
            yield


@dataclass
class Services:
    store: Store
    runner: InterviewRunner
    profile: Callable[[str, list[str] | None], ProfilerResult]
    questions: Callable[[JobProfile], QuestionBankDraft]
    judge_model: str
    voice: Voice | None = None
    locks: LockPool = field(default_factory=LockPool)


@lru_cache(maxsize=1)
def _retriever():
    from ai_interviewer.embeddings import OpenRouterEmbeddings
    from ai_interviewer.ingest import (
        open_collection,
        read_chunks_jsonl,
    )
    from ai_interviewer.retrieval import HybridRetriever

    embedder = OpenRouterEmbeddings()
    collection = open_collection(
        settings.INDEX_DIR,
        settings.COLLECTION_NAME,
        embedder,
    )

    return HybridRetriever(
        read_chunks_jsonl(settings.CHUNKS_PATH),
        collection,
        embedder,
    )

@log_call
def corpus_questions(profile: JobProfile) -> QuestionBankDraft:
    from ai_interviewer.api.errors import OutsideCorpusError
    from ai_interviewer.questions import generate_questions

    p = profile.profile

    retrieval = _retriever().retrieve(
        p.topics,
        p.level,
    )

    emit("retrieval", lambda: eval_checks.retrieval(retrieval, p.level))

    if retrieval.abstain:
        raise OutsideCorpusError(retrieval.reason)

    draft = generate_questions(p.level, retrieval)
    emit("grounding", lambda: eval_checks.grounding(draft, retrieval.evidence))
    return draft


@lru_cache(maxsize=1)
def default_services() -> Services:
    """
    Initialize expensive dependencies on the first request.
    """

    from ai_interviewer.evaluator import make_evaluator
    from ai_interviewer.feedback import make_reporter
    from ai_interviewer.models import model_name_for
    from ai_interviewer.profiler import profile_job

    runner = InterviewRunner(
        make_evaluator(),
        make_checkpointer(settings.CHECKPOINT_PATH),
        make_reporter(),
    )

    return Services(
        Store(),
        runner,
        profile_job,
        corpus_questions,
        model_name_for("evaluator"),
        voice=default_voice(),
    )


def get_services(request: Request) -> Services:
    services = request.app.state.services
    return services if services is not None else default_services()


ServicesDep = Annotated[
    Services,
    Depends(get_services),
]

import logging
from contextlib import contextmanager
from datetime import timedelta
from typing import Literal

from ai_interviewer import bank
from ai_interviewer.api.errors import ApiError, OutsideCorpusError
from ai_interviewer.api.schemas import InterviewOut, NextRoundOut, StepOut
from ai_interviewer.api.services import Services
from ai_interviewer.budget import round_scope
from ai_interviewer.config import settings
from ai_interviewer.enums import RoundType
from ai_interviewer.evals import checks as eval_checks
from ai_interviewer.evals.core import collecting, emit
from ai_interviewer.graph import StaleSubmissionError, Step
from ai_interviewer.schemas import JobProfile, QuestionBankDraft, Round
from ai_interviewer.store import (
    BudgetExceededError,
    NotFoundError,
    RoundIdRefused,
    RoundNotOpenError,
    new_round_id,
)
from ai_interviewer.logging_utils import log_call

log = logging.getLogger(__name__)


def to_out(step: Step) -> StepOut:
    p = step.payload

    if step.kind == "intro":
        return StepOut(
            kind="intro",
            message=p["message"],
        )

    if step.kind == "question":
        return StepOut(
            kind="question",
            index=p["index"],
            total=p["total"],
            text=p["text"],
        )

    if step.kind == "failed":
        return StepOut(
            kind="failed",
            failed_step=p["step"],
        )

    return StepOut(kind="finished")


def needs_confirmation(profile: JobProfile) -> bool:
    return profile.profile.confidence < settings.HIGH_LEVEL_CONFIDENCE


@contextmanager
def guard(
    what: str,
    svc: Services,
    round_id: str | None = None,
):
    """
    Convert pipeline and graph failures into api errors.
    """

    def step() -> StepOut | None:
        return to_out(svc.runner.current(round_id)) if round_id else None

    try:
        yield
    except ApiError:
        raise

    except BudgetExceededError as exc:
        raise ApiError(
            429,
            f"{exc}. Your answers are saved.",
            "budget_exceeded",
            step(),
        ) from exc

    except StaleSubmissionError as exc:
        raise ApiError(409, str(exc), "stale", step()) from exc

    except OutsideCorpusError as exc:
        raise ApiError(
            422,
            f"This job is outside the course material: {exc}",
            "outside_corpus",
        ) from exc

    except ValueError as exc:
        raise ApiError(
            422,
            str(exc),
            "bad_input",
        ) from exc

    except Exception as exc:
        log.exception("%s failed", what)

        raise ApiError(
            502,
            f"{what} failed. Your progress is saved; try again.",
            "provider_error",
            step(),
        ) from exc


def owned_round(
    svc: Services,
    interview_id: str,
    round_id: str,
) -> Round:
    try:
        rnd = svc.store.get_round(round_id)

    except NotFoundError:
        raise ApiError(
            404,
            "round not found",
            "not_found",
        ) from None

    if rnd.interview_id != interview_id:
        raise ApiError(
            404,
            "round not found",
            "not_found",
        )

    return rnd


def profile_of(
    svc: Services,
    interview_id: str,
) -> JobProfile:
    try:
        return svc.store.get_profile(interview_id)

    except NotFoundError:
        raise ApiError(
            404,
            "interview not found",
            "not_found",
        ) from None


def current_step(svc: Services, rnd: Round) -> Step:
    step = svc.runner.current(rnd.round_id)

    if step.kind == "finished" and not step.payload.get("done"):
        bank = svc.store.get_bank(rnd.round_id)

        level = profile_of(
            svc,
            rnd.interview_id,
        ).profile.level.value

        step = svc.runner.start(
            rnd.round_id,
            level,
            bank,
        )

    return step


def record_round(svc: Services, round_id: str, state: dict) -> None:
    with collecting(svc.store, round_id):
        emit(
            "scoring",
            lambda: eval_checks.scoring(
                state["questions"], state["evaluations"], state["answers"], svc.store.get_result(round_id)
            ),
        )
        emit("operations", lambda: eval_checks.operations(svc.store.usage(round_id)))


def settle(
    svc: Services,
    rnd: Round,
    step: Step,
) -> StepOut:
    """
    Save the completed round outcome once.
    """

    if step.kind == "finished":
        try:
            svc.store.complete_round(
                rnd.round_id,
                step.payload,
                svc.judge_model,
            )
        except RoundNotOpenError:
            pass
        else:  # first completion only
            record_round(svc, rnd.round_id, step.payload)

    return to_out(step)


def interview_out(
    interview_id: str,
    profile: JobProfile,
    status: Literal["needs_confirmation", "ready"],
    round_id: str | None = None,
    step: StepOut | None = None,
) -> InterviewOut:
    p = profile.profile

    return InterviewOut(
        interview_id=interview_id,
        status=status,
        level=p.level,
        level_evidence=p.evidence,
        topics=p.topics,
        round_id=round_id,
        step=step,
    )

@log_call
def compose_questions(svc: Services, profile: JobProfile, user_id: str) -> QuestionBankDraft:
    """Pick from your questions; generate from the course only to fill what they cannot cover."""
    published = svc.store.bank_questions()
    if not published:
        return svc.questions(profile)
    p = profile.profile
    topics = list(dict.fromkeys([*p.topics, *p.must_haves]))
    seen = svc.store.seen_questions(user_id)
    picked = bank.select(published, topics, p.level, seen, bank._embedder())
    generated = []
    if len(picked) < settings.QUESTION_COUNT:
        try:
            generated = svc.questions(profile).questions
        except OutsideCorpusError:
            raise OutsideCorpusError(
                f"only {len(picked)} of your questions match this role, and the course cannot fill the rest"
            ) from None
    draft = bank.assemble(picked, generated, p.level)
    emit("selection", lambda: eval_checks.selection(draft, picked, topics, p.level, seen))
    return draft

@log_call
def start_round(
    svc: Services,
    interview_id: str,
    profile: JobProfile,
    user_id: str,
) -> InterviewOut:
    round_id = new_round_id()
    svc.store.set_owner(round_id, user_id)

    with guard("Writing the questions", svc), round_scope(round_id), collecting(svc.store, round_id):
        draft = compose_questions(svc, profile, user_id)
        emit("questions", lambda: eval_checks.question_bank(draft, profile.profile.level))

    rnd, bank = svc.store.start_theory_round(
        interview_id,
        draft,
        round_id=round_id,
    )

    with guard("Starting the round", svc):
        step = svc.runner.start(
            rnd.round_id,
            profile.profile.level.value,
            bank,
        )

    return interview_out(
        interview_id,
        profile,
        "ready",
        rnd.round_id,
        to_out(step),
    )


def spoken_text(
    svc: Services,
    rnd: Round,
    current: StepOut,
    step: str,
) -> tuple[str, str | None]:
    """
    The words to say for the step the client asked for, and the words of the step after it.
    Only the step on screen can be spoken, so the voice never reads out a later question.
    """
    questions = svc.store.get_bank(rnd.round_id).questions

    if step == "intro":
        if current.kind != "intro":
            raise ApiError(409, "that is not the current step", "stale", current)
        return current.message or "", questions[0].draft.text if questions else None

    if current.kind != "question" or current.index != int(step):
        raise ApiError(409, "that is not the current step", "stale", current)

    upcoming = current.index + 1
    return current.text or "", questions[upcoming].draft.text if upcoming < len(questions) else None


def next_round(
    svc: Services,
    interview_id: str,
    round_id: str,
    res,
) -> NextRoundOut:
    try:
        svc.store.check_round_id(
            interview_id,
            round_id,
            RoundType.TECHNICAL,
        )

    except RoundIdRefused as exc:
        return NextRoundOut(
            name="technical",
            unlocked=False,
            reason=exc.reason.value,
        )

    return NextRoundOut(
        name="technical",
        unlocked=True,
        expires_at=res.created_at + timedelta(days=settings.ROUND_ID_TTL_DAYS),
    )

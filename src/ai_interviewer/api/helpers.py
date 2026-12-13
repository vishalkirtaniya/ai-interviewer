import logging
from contextlib import contextmanager
from datetime import timedelta
from typing import Literal

from ai_interviewer.api.errors import ApiError, OutsideCorpusError
from ai_interviewer.api.schemas import InterviewOut, NextRoundOut, StepOut
from ai_interviewer.api.services import Services
from ai_interviewer.budget import round_scope
from ai_interviewer.config import settings
from ai_interviewer.enums import RoundType
from ai_interviewer.graph import StaleSubmissionError, Step
from ai_interviewer.schemas import JobProfile, Round
from ai_interviewer.store import (
    BudgetExceededError,
    NotFoundError,
    RoundIdRefused,
    RoundNotOpenError,
    new_round_id,
)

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


def start_round(
    svc: Services,
    interview_id: str,
    profile: JobProfile,
) -> InterviewOut:
    round_id = new_round_id()

    with guard("Writing the questions", svc), round_scope(round_id):
        draft = svc.questions(profile)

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

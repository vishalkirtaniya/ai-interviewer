from fastapi import APIRouter

from ai_interviewer.api.errors import ApiError
from ai_interviewer.api.helpers import (
    guard,
    interview_out,
    needs_confirmation,
    profile_of,
    start_round,
)
from ai_interviewer.api.schemas import (
    ConfirmIn,
    InterviewIn,
    InterviewOut,
)
from ai_interviewer.api.services import ServicesDep
from ai_interviewer.budget import budget_scope
from ai_interviewer.profiler import confirm_level

router = APIRouter(tags=["interviews"])


@router.post(
    "/interviews",
    response_model=InterviewOut,
)
def create_interview(
    body: InterviewIn,
    svc: ServicesDep,
):
    with guard("Reading the job description", svc), budget_scope("profiler"):
        profiled = svc.profile(
            body.description,
            body.must_haves or None,
        )

    profile = profiled.profile

    if body.level:
        profile = confirm_level(profile, body.level)

    interview_id = svc.store.create_interview(profile)

    if needs_confirmation(profile):
        return interview_out(
            interview_id,
            profile,
            "needs_confirmation",
        )

    return start_round(
        svc,
        interview_id,
        profile,
    )


@router.post(
    "/interviews/{interview_id}/confirm-level",
    response_model=InterviewOut,
)
def confirm(
    interview_id: str,
    body: ConfirmIn,
    svc: ServicesDep,
):
    profile = profile_of(svc, interview_id)

    if not needs_confirmation(profile):
        raise ApiError(
            409,
            "the level is already confirmed",
            "already_confirmed",
        )

    profile = confirm_level(
        profile,
        body.level,
    )

    svc.store.update_profile(
        interview_id,
        profile,
    )

    return start_round(
        svc,
        interview_id,
        profile,
    )


@router.post(
    "/interviews/{interview_id}/rounds",
    response_model=InterviewOut,
)
def retake(
    interview_id: str,
    svc: ServicesDep,
):
    """Start a new round with new questions."""
    profile = profile_of(svc, interview_id)

    if needs_confirmation(profile):
        raise ApiError(
            409,
            "confirm the level first",
            "level_confirmation_needed",
        )
    return start_round(
        svc,
        interview_id,
        profile,
    )

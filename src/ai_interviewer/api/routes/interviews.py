from fastapi import APIRouter

from ai_interviewer.api.errors import ApiError
from ai_interviewer.api.helpers import (
    guard,
    interview_out,
    needs_confirmation,
    profile_of,
    start_round,
)
from ai_interviewer.api.routes.auth import UserDep, require_owner
from ai_interviewer.api.schemas import (
    ConfirmIn,
    InterviewIn,
    InterviewOut,
)
from ai_interviewer.api.services import ServicesDep
from ai_interviewer.budget import budget_scope
from ai_interviewer.evals import checks as eval_checks
from ai_interviewer.evals.core import collecting, emit
from ai_interviewer.profiler import confirm_level

router = APIRouter(tags=["interviews"])


@router.post(
    "/interviews",
    response_model=InterviewOut,
)
def create_interview(
    body: InterviewIn,
    svc: ServicesDep,
    user: UserDep,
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
    svc.store.set_owner(interview_id, user.user_id)

    with collecting(svc.store, interview_id):
        emit("profile", lambda: eval_checks.profile(profiled, body.description))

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
        user.user_id,
    )


@router.post(
    "/interviews/{interview_id}/confirm-level",
    response_model=InterviewOut,
)
def confirm(
    interview_id: str,
    body: ConfirmIn,
    svc: ServicesDep,
    user: UserDep,
):
    require_owner(svc, user, interview_id, "interview")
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
        user.user_id,
    )


@router.post(
    "/interviews/{interview_id}/rounds",
    response_model=InterviewOut,
)
def retake(
    interview_id: str,
    svc: ServicesDep,
    user: UserDep,
):
    """Start a new round with new questions."""
    require_owner(svc, user, interview_id, "interview")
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
        user.user_id,
    )

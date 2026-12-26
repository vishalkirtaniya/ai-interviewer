import logging
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Query
from fastapi.responses import Response

from ai_interviewer.api.errors import ApiError
from ai_interviewer.api.helpers import current_step, owned_round, spoken_text, to_out
from ai_interviewer.api.routes.auth import UserDep, require_owner
from ai_interviewer.api.schemas import VoiceStatusOut
from ai_interviewer.api.services import ServicesDep
from ai_interviewer.evals import checks as eval_checks
from ai_interviewer.evals.core import collecting, emit

log = logging.getLogger(__name__)
router = APIRouter(tags=["voice"])


@router.get("/voice", response_model=VoiceStatusOut)
def voice_status(svc: ServicesDep):
    """Lets the page decide whether to show the voice controls."""
    voice = svc.voice
    if voice is None or not voice.available:
        return VoiceStatusOut(available=False)
    return VoiceStatusOut(available=True, voice=voice.speaker.voice)


@router.get("/interviews/{interview_id}/rounds/{round_id}/speech")
def speech(
    interview_id: str,
    round_id: str,
    svc: ServicesDep,
    background: BackgroundTasks,
    user: UserDep,
    step: Annotated[str, Query(pattern=r"^(intro|\d{1,3})$")],
):
    """The interviewer saying the question that is on screen, as a WAV file."""
    require_owner(svc, user, interview_id, "round")
    rnd = owned_round(svc, interview_id, round_id)
    voice = svc.voice
    if voice is None or not voice.available:
        raise ApiError(
            503,
            "The interviewer's voice is not installed. Run scripts/download_tts.py.",
            "voice_unavailable",
        )

    text, upcoming = spoken_text(svc, rnd, to_out(current_step(svc, rnd)), step)
    try:
        audio = voice.audio(text)
    except ValueError as exc:
        raise ApiError(422, str(exc), "bad_input") from exc
    except Exception as exc:
        log.exception("speech synthesis failed")
        raise ApiError(
            502, "The voice failed. You can read the question on screen.", "voice_error"
        ) from exc

    with collecting(svc.store, round_id):
        emit("speech", lambda: eval_checks.speech(audio), step)

    if upcoming:  # get the next question's audio ready while the candidate answers this one
        background.add_task(voice.warm, upcoming)
    return Response(
        audio,
        media_type="audio/wav",
        headers={"Cache-Control": "private, max-age=3600"},  # a step's words never change
    )

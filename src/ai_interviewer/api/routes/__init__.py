from ai_interviewer.api.routes.evals import router as evals_router
from ai_interviewer.api.routes.interviews import router as interviews_router
from ai_interviewer.api.routes.rounds import router as rounds_router
from ai_interviewer.api.routes.voice import router as voice_router

__all__ = ["evals_router", "interviews_router", "rounds_router", "voice_router"]

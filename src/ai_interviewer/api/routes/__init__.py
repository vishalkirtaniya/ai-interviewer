from ai_interviewer.api.routes.interviews import router as interviews_router
from ai_interviewer.api.routes.rounds import router as rounds_router
from ai_interviewer.api.routes.voice import router as voice_router

__all__ = ["interviews_router", "rounds_router", "voice_router"]

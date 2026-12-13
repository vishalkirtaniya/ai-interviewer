from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from ai_interviewer.api.errors import ApiError
from ai_interviewer.api.routes import (
    interviews_router,
    rounds_router,
    voice_router,
)
from ai_interviewer.api.services import Services

STATIC = Path(__file__).resolve().parent.parent / "static"


def create_app(
    services: Services | None = None,
) -> FastAPI:
    app = FastAPI(title="AI Interviewer")

    app.state.services = services

    @app.exception_handler(ApiError)
    async def api_error_handler(
        request: Request,
        exc: ApiError,
    ):
        body = {
            "detail": exc.detail,
            "code": exc.code,
        }

        if exc.step:
            body["step"] = exc.step.model_dump()

        return JSONResponse(
            body,
            status_code=exc.status,
        )

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(
            STATIC / "index.html",
            headers={
                "Content-Security-Policy": (
                    "default-src 'self'; "
                    "style-src 'self' 'unsafe-inline'; "
                    "script-src 'self' 'unsafe-inline'; "
                    "connect-src 'self'; "
                    "frame-ancestors 'none'"
                ),
                "X-Content-Type-Options": "nosniff",
            },
        )

    app.include_router(interviews_router)
    app.include_router(rounds_router)
    app.include_router(voice_router)

    return app


app = create_app()

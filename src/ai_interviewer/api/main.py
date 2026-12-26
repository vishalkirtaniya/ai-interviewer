from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse

from ai_interviewer.api.errors import ApiError
from ai_interviewer.api.pages import page
from ai_interviewer.api.routes import (
    evals_router,
    interviews_router,
    rounds_router,
    voice_router,
)
from ai_interviewer.api.routes.auth import router as auth_router
from ai_interviewer.api.routes.auth import signed_in
from ai_interviewer.api.routes.bank import router as bank_router
from ai_interviewer.api.services import Services, ServicesDep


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
    def home(request: Request, svc: ServicesDep):
        if signed_in(request, svc) is None:
            return RedirectResponse("/login", status_code=303)
        return page("index.html")

    app.include_router(interviews_router)
    app.include_router(rounds_router)
    app.include_router(voice_router)
    app.include_router(evals_router)
    app.include_router(auth_router)
    app.include_router(bank_router)

    return app


app = create_app()

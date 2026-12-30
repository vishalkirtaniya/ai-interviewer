import logging
import time

from urllib.parse import urlsplit
from fastapi.middleware.cors import CORSMiddleware
from ai_interviewer.config import settings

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
from ai_interviewer.logging_utils import new_request_id, request_id, setup_logging

log = logging.getLogger("ai_interviewer.http")


def create_app(
    services: Services | None = None,
) -> FastAPI:
    setup_logging()
    log.info("logging is on")

    app = FastAPI(title="AI Interviewer")

    app.state.services = services

    origins = [o.strip().rstrip("/") for o in settings.CORS_ORIGINS.split(",") if o.strip()]

    @app.middleware("http")
    async def check_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if (
            request.method not in ("GET", "HEAD", "OPTIONS")
            and origin
            and origin not in origins
            and urlsplit(origin).netloc != request.headers.get("host")
        ):
            return JSONResponse(
                {"detail": "origin not allowed", "code": "bad_origin"}, status_code=403
            )
        return await call_next(request)

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        request_id.set(new_request_id())
        start = time.perf_counter()
        response = await call_next(request)
        log.info(
            "%s %s -> %s (%.2fs)",
            request.method,
            request.url.path,
            response.status_code,
            time.perf_counter() - start,
        )
        return response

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

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["*"],
    )

    app.include_router(interviews_router)
    app.include_router(rounds_router)
    app.include_router(voice_router)
    app.include_router(evals_router)
    app.include_router(auth_router)
    app.include_router(bank_router)

    return app


app = create_app()
from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from ai_interviewer import auth
from ai_interviewer.api.errors import ApiError
from ai_interviewer.api.pages import page
from ai_interviewer.api.services import ServicesDep
from ai_interviewer.config import settings

COOKIE = "session"
router = APIRouter(tags=["auth"])
throttle = auth.Throttle()


@dataclass(frozen=True)
class User:
    user_id: str
    email: str
    is_admin: bool


def signed_in(request: Request, svc) -> User | None:
    token = request.cookies.get(COOKIE)
    row = svc.store.session_user(auth.token_hash(token)) if token else None
    return User(row[0], row[1], bool(row[2])) if row else None


def current_user(request: Request, svc: ServicesDep) -> User:
    user = signed_in(request, svc)
    if user is None:
        raise ApiError(401, "please sign in", "not_signed_in")
    return user


UserDep = Annotated[User, Depends(current_user)]


def require_owner(svc, user: User, item_id: str, what: str) -> None:
    if not svc.store.owns(user.user_id, item_id):  # 404, so IDs cannot be probed
        raise ApiError(404, f"{what} not found", "not_found")


class Credentials(BaseModel):
    email: str = Field(max_length=254, pattern=r"^\s*[^@\s]+@[^@\s]+\.[^@\s]+\s*$")
    password: str = Field(min_length=8, max_length=128)


def _sign_in(request: Request, response: Response, svc, user_id: str) -> None:
    response.set_cookie(
        COOKIE,
        auth.start_session(svc.store, user_id),
        max_age=settings.SESSION_TTL_DAYS * 86400,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
    )


@router.get("/login", include_in_schema=False)
def login_page(request: Request, svc: ServicesDep):
    if signed_in(request, svc):
        return RedirectResponse("/", status_code=303)
    return page("login.html")


@router.post("/auth/signup", status_code=201)
def signup(body: Credentials, request: Request, response: Response, svc: ServicesDep):
    if not settings.SIGNUPS_ENABLED:
        raise ApiError(403, "new accounts are switched off", "signups_off")
    email = body.email.strip().lower()
    user_id = svc.store.create_user(email, auth.hash_password(body.password))
    if user_id is None:
        raise ApiError(409, "that email already has an account; sign in instead", "email_taken")
    _sign_in(request, response, svc, user_id)
    return {"email": email}


@router.post("/auth/signin")
def signin(body: Credentials, request: Request, response: Response, svc: ServicesDep):
    email = body.email.strip().lower()
    key = (request.client.host if request.client else "", email)
    if throttle.blocked(key):
        raise ApiError(429, "too many attempts; try again in 15 minutes", "throttled")
    row = svc.store.login_record(email)
    if not auth.verify_password(body.password, row[1] if row else None):
        throttle.failed(key)
        raise ApiError(401, "wrong email or password", "bad_credentials")
    throttle.clear(key)
    _sign_in(request, response, svc, row[0])
    return {"email": email}


@router.post("/auth/signout", status_code=204)
def signout(request: Request, response: Response, svc: ServicesDep):
    if token := request.cookies.get(COOKIE):
        svc.store.delete_session(auth.token_hash(token))
    response.delete_cookie(COOKIE)


@router.get("/auth/me")
def me(user: UserDep):
    return {"email": user.email, "is_admin": user.is_admin}

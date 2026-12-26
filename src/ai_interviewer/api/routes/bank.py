import secrets
import threading
from collections import Counter

from fastapi import APIRouter, BackgroundTasks, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from ai_interviewer import bank
from ai_interviewer.api.errors import ApiError
from ai_interviewer.api.pages import page
from ai_interviewer.api.routes.auth import User, UserDep, signed_in
from ai_interviewer.api.services import ServicesDep
from ai_interviewer.evals import checks
from ai_interviewer.evals.core import collecting, emit

router = APIRouter(tags=["question bank"])
_drafting = threading.Lock()


class UploadIn(BaseModel):
    items: list


class PublishIn(BaseModel):
    edits: dict[str, dict] = {}


def _admin(user: User) -> None:
    if not user.is_admin:
        raise ApiError(403, "only admins can manage questions", "forbidden")


def _upload(svc, upload_id: str) -> dict:
    found = svc.store.get_upload(upload_id)
    if not found:
        raise ApiError(404, "upload not found", "not_found")
    for q in found["items"]:
        points = q["key_points"]
        q["weak"] = bool(points) and bank.support(points, q["answer"]) < 0.3
    return found


@router.get("/questions", include_in_schema=False)
def questions_page(request: Request, svc: ServicesDep):
    if signed_in(request, svc) is None:
        return RedirectResponse("/login", status_code=303)
    return page("questions.html")


@router.get("/api/bank")
def summary(svc: ServicesDep, user: UserDep):
    _admin(user)
    rows = svc.store.bank_questions()
    counts = Counter((q["category"], q["difficulty"]) for q in rows)
    table = {}
    for (category, difficulty), n in sorted(counts.items()):
        table.setdefault(category, {})[difficulty] = n
    return {"total": len(rows), "categories": table, "pending": svc.store.pending_upload()}


def _draft(store, upload_id):
    try:
        bank.draft_points(store, upload_id)
        with collecting(store, f"bank:{upload_id}"):
            emit("upload", lambda: checks.upload(store.get_upload(upload_id)["items"], []))
    finally:
        _drafting.release()


@router.post("/api/bank/uploads", status_code=202)
def upload(body: UploadIn, svc: ServicesDep, user: UserDep, background: BackgroundTasks):
    _admin(user)
    items, problems = bank.parse_upload(body.items)
    if problems:
        raise ApiError(422, "\n".join(problems), "bad_file")
    changed = bank.changes(items, {q["id"]: q for q in svc.store.bank_questions()})
    if not changed:
        return {"upload_id": None, "changed": 0}
    if not _drafting.acquire(blocking=False):
        raise ApiError(409, "another upload is still being prepared", "busy")
    upload_id = f"up_{secrets.token_urlsafe(9)}"
    try:
        svc.store.save_upload(upload_id, changed, "drafting")
    except Exception:
        _drafting.release()
        raise
    background.add_task(_draft, svc.store, upload_id)
    return {"upload_id": upload_id, "changed": len(changed)}


@router.get("/api/bank/uploads/{upload_id}")
def preview(upload_id: str, svc: ServicesDep, user: UserDep):
    _admin(user)
    return _upload(svc, upload_id)


@router.post("/api/bank/uploads/{upload_id}/publish")
def publish(upload_id: str, body: PublishIn, svc: ServicesDep, user: UserDep):
    _admin(user)
    status = _upload(svc, upload_id)["status"]
    if status == "published" or (status == "drafting" and _drafting.locked()):
        raise ApiError(409, "this upload cannot be published now", "busy")
    try:
        count, embedded = bank.publish(svc.store, upload_id, body.edits)
    except ValueError as exc:
        raise ApiError(422, str(exc), "bad_points") from exc
    return {"published": count, "embedded": embedded}

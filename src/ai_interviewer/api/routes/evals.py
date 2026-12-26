import threading

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from ai_interviewer.api.errors import ApiError
from ai_interviewer.api.helpers import guard
from ai_interviewer.api.pages import page
from ai_interviewer.api.routes.auth import User, UserDep, require_owner, signed_in
from ai_interviewer.api.services import ServicesDep
from ai_interviewer.config import settings
from ai_interviewer.evals import judge, offline
from ai_interviewer.store import NotFoundError


def _enabled():
    if not settings.EVALS_ENABLED:
        raise ApiError(404, "evals are switched off", "not_found")


router = APIRouter(tags=["evals"], dependencies=[Depends(_enabled)])
_running = threading.Lock()  # one suite run at a time
_reviewing = threading.Lock()


class RunIn(BaseModel):
    suites: list[str] = Field(default_factory=list)
    live: bool = False


@router.get("/evals", include_in_schema=False)
def dashboard(request: Request, svc: ServicesDep):
    if signed_in(request, svc) is None:
        return RedirectResponse("/login", status_code=303)
    return page("evals.html")


def _require_admin(user: User) -> None:
    if not user.is_admin:
        raise ApiError(403, "test runs are for admins", "forbidden")


def _finished(svc, round_id: str) -> bool:
    return svc.store.get_result(round_id) is not None


def _report(svc, round_id: str) -> dict:
    records = svc.store.get_evals(round_id)
    try:
        records = svc.store.get_evals(svc.store.get_round(round_id).interview_id) + records
    except NotFoundError:
        pass  # question writing failed, so the round was never saved
    finished = _finished(svc, round_id)
    if not finished:  # per-answer results would reveal scores before the round ends
        records = [r for r in records if r["stage"] != "evaluation"]
    if not records:
        raise ApiError(404, "no eval results for this round", "not_found")
    return {"round_id": round_id, "finished": finished, "records": records}


@router.get("/api/evals/overview")
def overview(svc: ServicesDep, user: UserDep):
    rounds = []
    for round_id, at in svc.store.eval_scopes(user.user_id):
        try:
            report = _report(svc, round_id)
        except ApiError:
            continue
        rounds.append(
            {
                "round_id": round_id,
                "at": at,
                "finished": report["finished"],
                "summary": offline.summarise(report["records"]),
            }
        )
    runs = [
        {**r, "report": None, "summary": (r["report"] or {}).get("summary")}
        for r in (svc.store.eval_runs() if user.is_admin else [])
    ]
    return {
        "suites": list(offline.SUITES),
        "is_admin": user.is_admin,
        "has_key": bool(settings.OPENROUTER_API_KEY),
        "rounds": rounds,
        "runs": runs,
    }


@router.get("/api/evals/rounds/{round_id}")
def round_report(round_id: str, svc: ServicesDep, user: UserDep):
    require_owner(svc, user, round_id, "round")
    return _report(svc, round_id)


@router.post("/api/evals/rounds/{round_id}/review")
def review(round_id: str, svc: ServicesDep, user: UserDep):
    require_owner(svc, user, round_id, "round")
    if not _finished(svc, round_id):
        raise ApiError(409, "only a finished round can be reviewed", "round_not_finished")
    if not _reviewing.acquire(blocking=False):
        raise ApiError(409, "a review is already running", "busy")
    try:
        with guard("The model review", svc):
            judge.judge_round(svc.store, round_id)
    finally:
        _reviewing.release()
    return _report(svc, round_id)


def _run(store, run_id, names, live):
    try:
        offline.execute(store, run_id, names, live)
    finally:
        _running.release()


@router.post("/api/evals/runs", status_code=202)
def start_run(body: RunIn, svc: ServicesDep, user: UserDep, background: BackgroundTasks):
    _require_admin(user)
    names = body.suites or list(offline.SUITES)
    if set(names) - set(offline.SUITES):
        raise ApiError(422, "unknown suite", "bad_input")
    if not _running.acquire(blocking=False):
        raise ApiError(409, "a test run is already in progress", "busy")
    try:
        run_id = offline.new_run(svc.store, names, body.live)
    except Exception:
        _running.release()
        raise
    background.add_task(_run, svc.store, run_id, names, body.live)
    return {"run_id": run_id}


@router.get("/api/evals/runs/{run_id}")
def run_report(run_id: str, svc: ServicesDep, user: UserDep):
    _require_admin(user)
    found = svc.store.get_eval_run(run_id)
    if not found:
        raise ApiError(404, "run not found", "not_found")
    return found

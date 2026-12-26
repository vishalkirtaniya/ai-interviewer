import json
import re
import uuid

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from ai_interviewer.api.main import create_app
from ai_interviewer.api.services import Services
from ai_interviewer.config import settings
from ai_interviewer.evals import checks, judge, offline
from ai_interviewer.evaluator import make_evaluator
from ai_interviewer.feedback import make_reporter
from ai_interviewer.graph import InterviewRunner, make_checkpointer
from ai_interviewer.profiler import ProfilerResult, RuleVerdict
from ai_interviewer.store import Store

from .helpers_auth import sign_up
from .test_api import job_profile
from .test_graph import N
from .test_store import draft

ANSWER = "this is my detailed answer"


class FakeModel:
    """Grades with one real quote and one invented one, writes feedback, or rates records."""

    def invoke(self, messages):
        system, user = messages[0].content, messages[1].content
        if "evaluator" in system:
            reply = {
                "hits": [
                    {"point": 0, "quote": "my detailed answer"},
                    {"point": 1, "quote": "words never said here"},
                ],
                "summary": "ok",
            }
        elif "audit" in system:
            ids = re.findall(r'"id": (\d+)', user)
            reply = {"items": [{"id": int(i), "rating": 4, "reason": "fine"} for i in ids]}
        else:
            reply = {"pros": ["clear"], "cons": ["shallow"], "improvement_areas": ["depth"]}
        return AIMessage(content=json.dumps(reply))


def client_for(tmp_path):
    store = Store(tmp_path / "app.db")
    runner = InterviewRunner(
        make_evaluator(FakeModel()),
        make_checkpointer(tmp_path / "cp.db"),
        make_reporter(FakeModel()),
    )
    profile = lambda text, musts: ProfilerResult(
        job_profile(), False, RuleVerdict(None, 0.0, [], False)
    )
    svc = Services(store, runner, profile, lambda p: draft(), "judge")
    return sign_up(TestClient(create_app(svc))), svc


def say(client, iv, rid, index=None):
    body = {"text": ANSWER} if index is None else {"text": ANSWER, "question_index": index}
    return client.post(
        f"/interviews/{iv}/rounds/{rid}/answer",
        json=body,
        headers={"Idempotency-Key": uuid.uuid4().hex},
    )


def test_a_round_records_every_stage_and_hides_scores_until_the_end(tmp_path):
    client, svc = client_for(tmp_path)
    out = client.post("/interviews", json={"description": "Junior AI engineer"}).json()
    iv, rid = out["interview_id"], out["round_id"]
    say(client, iv, rid)
    say(client, iv, rid, 0)
    early = client.get(f"/api/evals/rounds/{rid}").json()
    assert {r["stage"] for r in early["records"]} == {"profile", "questions"}
    assert client.post(f"/api/evals/rounds/{rid}/review").status_code == 409
    for i in range(1, N):
        say(client, iv, rid, i)
    client.get(f"/interviews/{iv}/rounds/{rid}/result")
    report = client.get(f"/api/evals/rounds/{rid}")
    records = report.json()["records"]
    assert {r["stage"] for r in records} == {
        "profile",
        "questions",
        "evaluation",
        "feedback",
        "scoring",
        "operations",
    }
    graded = [r for r in records if r["stage"] == "evaluation"]
    assert len(graded) == N and graded[0]["status"] == "warn"  # the invented quote was caught
    assert "point a0 here" not in report.text and iv not in report.text
    assert iv not in client.get("/api/evals/overview").text

    judge.judge_round(svc.store, rid, FakeModel())
    stages = {r["stage"] for r in svc.store.get_evals(rid)}
    assert {"judge_questions", "judge_answers", "judge_feedback"} <= stages


def test_a_broken_eval_never_breaks_the_interview(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("bad check")

    monkeypatch.setattr(checks, "question_bank", boom)
    client, _ = client_for(tmp_path)
    assert client.post("/interviews", json={"description": "Junior AI engineer"}).status_code == 200


def test_code_suites_pass_and_model_cases_are_skipped_not_passed():
    records = offline.run_suites(["judge", "scoring"], live=False)
    assert not [r for r in records if r["status"] == "fail"]
    assert all(r["status"] == "skip" for r in records if r["subject"].startswith("model:"))


def test_dashboard_runs_a_suite_and_can_be_switched_off(tmp_path, monkeypatch):
    client, svc = client_for(tmp_path)
    assert client.post("/api/evals/runs", json={}).status_code == 403
    assert svc.store.make_admin("user@example.com")
    assert "Eval results" in client.get("/evals").text
    run_id = client.post("/api/evals/runs", json={"suites": ["scoring"]}).json()["run_id"]
    run = client.get(f"/api/evals/runs/{run_id}").json()
    assert run["status"] == "done" and run["report"]["summary"]["pass"] == 3
    assert client.post("/api/evals/runs", json={"suites": ["nope"]}).status_code == 422
    object.__setattr__(settings, "EVALS_ENABLED", False)
    try:
        assert client.get("/api/evals/overview").status_code == 404
    finally:
        object.__setattr__(settings, "EVALS_ENABLED", True)

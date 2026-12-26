import uuid

from fastapi.testclient import TestClient

from ai_interviewer.api.errors import OutsideCorpusError
from ai_interviewer.api.main import create_app
from ai_interviewer.api.services import Services
from ai_interviewer.config import settings
from ai_interviewer.enums import RoundStatus
from ai_interviewer.profiler import ProfilerResult, RuleVerdict
from ai_interviewer.schemas import JobProfile, JobProfileDraft
from ai_interviewer.store import BudgetExceededError, Store

from .helpers_auth import sign_up
from .test_feedback import Writer, make_runner
from .test_graph import FakeEvaluator, N
from .test_store import Scripted, draft


def job_profile(confidence=0.9, level="junior"):
    d = JobProfileDraft(
        level=level,
        confidence=confidence,
        evidence=["a signal"],
        topics=["prompt engineering for chat models"],
    )
    return JobProfile(level_source="rules", profile=d)


def build(tmp_path, evaluator=None, confidence=0.9, profile_fn=None, questions_fn=None):
    store = Store(tmp_path / "app.db")
    runner = make_runner(tmp_path, Writer(), evaluator or Scripted([4] * N))

    def default_profile(text, musts):
        return ProfilerResult(
            job_profile(confidence),
            confidence < settings.HIGH_LEVEL_CONFIDENCE,
            RuleVerdict(None, 0.0, [], False),
        )

    return Services(
        store, runner, profile_fn or default_profile, questions_fn or (lambda p: draft()), "judge"
    )


def client_for(tmp_path, **kw):
    svc = build(tmp_path, **kw)
    return sign_up(TestClient(create_app(svc))), svc


def create(client, **body):
    return client.post("/interviews", json={"description": "Junior AI engineer role", **body})


def answer(client, iv, rid, text="my answer", index=None, key=None):
    body = {"text": text}
    if index is not None:
        body["question_index"] = index
    return client.post(
        f"/interviews/{iv}/rounds/{rid}/answer",
        json=body,
        headers={"Idempotency-Key": key or uuid.uuid4().hex},
    )


def finish(client, iv, rid):
    r = answer(client, iv, rid, "hello")
    for i in range(N):
        r = answer(client, iv, rid, f"answer {i}", index=i)
    return r


def start(client):
    out = create(client).json()
    return out["interview_id"], out["round_id"], out


def test_a_full_round_works_end_to_end_and_never_leaks_rubrics(tmp_path):
    client, svc = client_for(tmp_path)
    iv, rid, out = start(client)
    assert out["status"] == "ready" and out["step"]["kind"] == "intro"
    seen = [client.get("/").text, str(out)]
    r = answer(client, iv, rid, "hi, I am a tester")
    assert r.json()["kind"] == "question" and r.json()["index"] == 0 and r.json()["total"] == N
    for i in range(N):
        r = answer(client, iv, rid, f"answer {i}", index=i)
        seen.append(r.text)
    assert r.json() == {
        "kind": "finished",
        "message": None,
        "index": None,
        "total": None,
        "text": None,
        "failed_step": None,
    }
    res = client.get(f"/interviews/{iv}/rounds/{rid}/result")
    seen.append(res.text)
    body = res.json()
    assert body["weighted_total"] == 0.8 and body["passed"] and not body["core_failed"]
    assert body["pros"] and len(body["questions"]) == N
    assert (
        body["next_round"]["unlocked"]
        and body["usage"]["call_budget"] == settings.ROUND_CALL_BUDGET
    )
    assert svc.store.get_round(rid).status == RoundStatus.COMPLETED
    assert not any("point a0 here" in t or "rubric" in t.lower() for t in seen)


def test_failed_round_shows_why_the_next_round_is_locked(tmp_path):
    client, _ = client_for(tmp_path, evaluator=Scripted([3] * N))
    iv, rid, _ = start(client)
    finish(client, iv, rid)
    body = client.get(f"/interviews/{iv}/rounds/{rid}/result").json()
    assert not body["passed"] and body["next_round"] == {
        "name": "technical",
        "unlocked": False,
        "reason": "not_passed",
        "expires_at": None,
    }


def test_retake_makes_a_new_round_and_keeps_the_old_result(tmp_path):
    client, _ = client_for(tmp_path, evaluator=Scripted([3] * N))
    iv, rid, _ = start(client)
    finish(client, iv, rid)
    again = client.post(f"/interviews/{iv}/rounds").json()
    assert again["round_id"] != rid and again["step"]["kind"] == "intro"
    assert client.get(f"/interviews/{iv}/rounds/{rid}/result").status_code == 200
    assert client.get(f"/interviews/{iv}/rounds/{again['round_id']}/result").status_code == 409


def test_low_confidence_level_must_be_confirmed_before_any_round(tmp_path):
    client, svc = client_for(tmp_path, confidence=0.3)
    out = create(client).json()
    iv = out["interview_id"]
    assert out["status"] == "needs_confirmation" and out["round_id"] is None
    r = client.post(f"/interviews/{iv}/rounds")
    assert r.status_code == 409 and r.json()["code"] == "level_confirmation_needed"
    ok = client.post(f"/interviews/{iv}/confirm-level", json={"level": "mid"}).json()
    assert ok["status"] == "ready" and ok["level"] == "mid" and ok["round_id"]
    again = client.post(f"/interviews/{iv}/confirm-level", json={"level": "senior"})
    assert again.status_code == 409 and again.json()["code"] == "already_confirmed"
    assert svc.store.get_profile(iv).profile.level.value == "mid"


def test_an_explicit_level_skips_confirmation(tmp_path):
    client, _ = client_for(tmp_path, confidence=0.3)
    assert create(client, level="senior").json()["status"] == "ready"


def test_a_job_outside_the_course_is_refused_without_a_round(tmp_path):
    def nothing(profile):
        raise OutsideCorpusError("no topic matches the course material")

    client, svc = client_for(tmp_path, questions_fn=nothing)
    r = create(client)
    assert r.status_code == 422 and r.json()["code"] == "outside_corpus"
    with svc.store._read() as c:
        assert c.execute("SELECT COUNT(*) FROM rounds").fetchone()[0] == 0


def test_bad_input_and_profiler_failures_are_clean_errors(tmp_path):
    def empty(text, musts):
        raise ValueError("the job description is empty")

    def down(text, musts):
        raise RuntimeError("provider down")

    c1, _ = client_for(tmp_path / "a", profile_fn=empty)
    assert create(c1).status_code == 422 and create(c1).json()["code"] == "bad_input"
    c2, _ = client_for(tmp_path / "b", profile_fn=down)
    assert create(c2).status_code == 502 and create(c2).json()["code"] == "provider_error"
    assert c1.post("/interviews", json={"description": ""}).status_code == 422


def test_idempotent_answers_are_scored_once(tmp_path):
    ev = FakeEvaluator()
    client, _ = client_for(tmp_path, evaluator=ev)
    iv, rid, _ = start(client)
    answer(client, iv, rid, "hello")
    first = answer(client, iv, rid, "my first answer", index=0, key="same-key-123")
    second = answer(client, iv, rid, "my first answer", index=0, key="same-key-123")
    assert second.json() == first.json() and second.headers["Idempotent-Replay"] == "true"
    assert len(ev.calls) == 1
    clash = answer(client, iv, rid, "a different answer", index=0, key="same-key-123")
    assert clash.status_code == 422 and clash.json()["code"] == "idempotency_conflict"
    missing = client.post(
        f"/interviews/{iv}/rounds/{rid}/answer", json={"text": "x", "question_index": 1}
    )
    assert missing.status_code == 422


def test_a_stale_answer_gets_409_with_the_current_question(tmp_path):
    client, _ = client_for(tmp_path)
    iv, rid, _ = start(client)
    answer(client, iv, rid, "hello")
    r = answer(client, iv, rid, "late", index=3)
    assert r.status_code == 409 and r.json()["code"] == "stale"
    assert r.json()["step"]["kind"] == "question" and r.json()["step"]["index"] == 0


def test_too_long_answers_are_refused(tmp_path):
    client, _ = client_for(tmp_path)
    iv, rid, _ = start(client)
    r = answer(client, iv, rid, "x" * (settings.MAX_ANSWER_CHARS + 1))
    assert r.status_code == 422


def test_a_provider_failure_is_saved_and_can_be_retried(tmp_path):
    client, _ = client_for(tmp_path, evaluator=FakeEvaluator(fail_on_call=1))
    iv, rid, _ = start(client)
    answer(client, iv, rid, "hello")
    r = answer(client, iv, rid, "my answer", index=0)
    assert r.status_code == 502 and r.json()["code"] == "provider_error"
    assert r.json()["step"]["kind"] == "failed"
    q = client.get(f"/interviews/{iv}/rounds/{rid}/question").json()
    assert q["kind"] == "failed"
    blocked = answer(client, iv, rid, "again", index=0)
    assert blocked.status_code == 409
    nxt = client.post(f"/interviews/{iv}/rounds/{rid}/retry").json()
    assert nxt["kind"] == "question" and nxt["index"] == 1
    nothing = client.post(f"/interviews/{iv}/rounds/{rid}/retry")
    assert nothing.status_code == 409 and nothing.json()["code"] == "not_failed"


def test_an_exhausted_budget_is_a_429_and_the_answer_is_kept(tmp_path):
    def over_budget(question, answer):
        raise BudgetExceededError("rnd", "call", 25, 25)

    client, _ = client_for(tmp_path, evaluator=over_budget)
    iv, rid, _ = start(client)
    answer(client, iv, rid, "hello")
    r = answer(client, iv, rid, "my answer", index=0)
    assert r.status_code == 429 and r.json()["code"] == "budget_exceeded"
    assert r.json()["step"]["kind"] == "failed"


def test_rounds_are_only_reachable_through_their_own_interview(tmp_path):
    client, _ = client_for(tmp_path)
    iv, rid, _ = start(client)
    other = create(client).json()["interview_id"]
    for path in (
        f"/interviews/{other}/rounds/{rid}/question",
        f"/interviews/{iv}/rounds/rnd_nope/question",
        f"/interviews/{iv}/rounds/rnd_nope/result",
    ):
        r = client.get(path)
        assert r.status_code == 404 and r.json()["code"] == "not_found"
    assert answer(client, other, rid).status_code == 404
    assert client.post("/interviews/iv_nope/rounds").status_code == 404


def test_result_is_refused_until_the_round_is_finished(tmp_path):
    client, _ = client_for(tmp_path)
    iv, rid, _ = start(client)
    r = client.get(f"/interviews/{iv}/rounds/{rid}/result")
    assert r.status_code == 409 and r.json()["code"] == "round_not_finished"


def test_a_saved_round_whose_graph_never_started_is_started_on_first_read(tmp_path):
    client, svc = client_for(tmp_path)
    iv = svc.store.create_interview(job_profile())
    rnd, _ = svc.store.start_theory_round(iv, draft())
    user_id = svc.store.login_record("user@example.com")[0]
    svc.store.set_owner(iv, user_id)
    r = client.get(f"/interviews/{iv}/rounds/{rnd.round_id}/question")
    assert r.status_code == 200 and r.json()["kind"] == "intro"


def test_a_round_resumes_after_a_server_restart(tmp_path):
    client, _ = client_for(tmp_path)
    iv, rid, _ = start(client)
    answer(client, iv, rid, "hello")
    for i in range(3):
        answer(client, iv, rid, f"answer {i}", index=i)
    restarted = TestClient(create_app(build(tmp_path)), cookies=client.cookies)
    q = restarted.get(f"/interviews/{iv}/rounds/{rid}/question").json()
    assert q["kind"] == "question" and q["index"] == 3
    for i in range(3, N):
        answer(restarted, iv, rid, f"answer {i}", index=i)
    assert restarted.get(f"/interviews/{iv}/rounds/{rid}/result").json()["passed"]


def test_the_page_is_served_with_a_content_security_policy(tmp_path):
    client, _ = client_for(tmp_path)
    r = client.get("/")
    assert r.status_code == 200 and "AI Interviewer" in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]

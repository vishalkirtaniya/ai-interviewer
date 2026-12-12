from datetime import timedelta

import pytest

from ai_interviewer.config import settings
from ai_interviewer.enums import RoundStatus, RoundType
from ai_interviewer.schemas import EvaluationDraft, JobProfile, JobProfileDraft, QuestionBankDraft
from ai_interviewer.store import (
    NotFoundError,
    RefusalReason,
    RoundIdRefused,
    RoundNotOpenError,
    Store,
)

from .test_feedback import Writer, make_runner
from .test_graph import N, make_bank

TTL = timedelta(days=settings.ROUND_ID_TTL_DAYS)


class Scripted:  # scores question i with scores[i]; 0 means a miss
    def __init__(self, scores):
        self.scores = scores

    def __call__(self, question, answer):
        s = self.scores[question["index"]]
        return EvaluationDraft(
            rubric_hits=[0] if s else [],
            score=s,
            evidence="a quote" if s else "",
            summary="ok",
            needs_followup=False,
        )


def profile():
    draft = JobProfileDraft(
        level="junior",
        confidence=0.9,
        evidence=["junior role"],
        topics=["prompt engineering for chat models"],
    )
    return JobProfile(level_source="rules", profile=draft)


def draft():
    return QuestionBankDraft(questions=[q.draft for q in make_bank().questions])


def play_and_save(tmp_path, store, interview_id, scores):
    """Start a round in the store, run the real graph, save the outcome."""
    rnd, bank = store.start_theory_round(interview_id, draft())
    runner = make_runner(tmp_path, Writer(), Scripted(scores))
    runner.start(rnd.round_id, "junior", bank)
    runner.submit(rnd.round_id, "Hi")
    for i in range(N):
        step = runner.submit(rnd.round_id, "" if scores[i] == 0 and i == 5 else f"answer {i}", i)
    store.complete_round(rnd.round_id, step.payload, "judge-model")
    return rnd


@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "app.db")
    return tmp_path, store, store.create_interview(profile())


def test_records_survive_reopening_the_database(env):
    tmp_path, store, iv = env
    rnd = play_and_save(tmp_path, store, iv, [4] * N)
    again = Store(tmp_path / "app.db")
    assert again.get_profile(iv).profile == profile().profile
    assert again.get_round(rnd.round_id).status == RoundStatus.COMPLETED
    assert len(again.get_bank(rnd.round_id).questions) == N
    assert len(again.get_evaluations(rnd.round_id)) == N
    assert again.get_result(rnd.round_id).weighted_total == 0.8


def test_skipped_answer_is_stored_as_empty_text_with_a_zero(env):
    tmp_path, store, iv = env
    scores = [4] * N
    scores[5] = 0
    rnd = play_and_save(tmp_path, store, iv, scores)
    ev = store.get_evaluations(rnd.round_id)[5]
    assert ev.answer_text == "" and ev.evaluation.score == 0
    assert store.get_evaluations(rnd.round_id)[0].answer_text == "answer 0"


def test_a_round_cannot_be_completed_twice(env):
    tmp_path, store, iv = env
    rnd = play_and_save(tmp_path, store, iv, [4] * N)
    runner = make_runner(tmp_path, Writer(), Scripted([4] * N))
    state = runner.graph.get_state(runner._config(rnd.round_id)).values
    with pytest.raises(RoundNotOpenError):
        store.complete_round(rnd.round_id, state, "judge-model")


def test_forged_results_are_refused(env):
    tmp_path, store, iv = env
    rnd, bank = store.start_theory_round(iv, draft())
    runner = make_runner(tmp_path, Writer(), Scripted([2] * N))
    runner.start(rnd.round_id, "junior", bank)
    runner.submit(rnd.round_id, "Hi")
    for i in range(N):
        step = runner.submit(rnd.round_id, f"answer {i}", i)
    state = step.payload
    for change in ({"weighted_total": 1.0}, {"threshold": 0.1}, {"round_id": "rnd_other"}):
        forged = {**state, "result": {**state["result"], **change}}
        with pytest.raises(ValueError):
            store.complete_round(rnd.round_id, forged, "judge-model")
    assert store.get_round(rnd.round_id).status == RoundStatus.IN_PROGRESS
    assert store.get_result(rnd.round_id) is None


def test_exactly_80_percent_unlocks_and_the_new_round_is_linked(env):
    tmp_path, store, iv = env
    rnd = play_and_save(tmp_path, store, iv, [4] * N)
    nxt = store.unlock_next_round(iv, rnd.round_id)
    assert nxt.round_type == RoundType.TECHNICAL and nxt.previous_round_id == rnd.round_id
    assert store.get_round(nxt.round_id) == nxt


@pytest.mark.parametrize("scores", [[4] * 9 + [3], [5] * 2 + [0] + [5] * 7])  # 78%, and a core zero
def test_below_the_gate_or_a_core_zero_is_refused(env, scores):
    tmp_path, store, iv = env
    rnd = play_and_save(tmp_path, store, iv, scores)
    with pytest.raises(RoundIdRefused) as err:
        store.unlock_next_round(iv, rnd.round_id)
    assert err.value.reason == RefusalReason.NOT_PASSED


def test_unknown_foreign_and_unfinished_ids_are_refused(env):
    tmp_path, store, iv = env
    rnd = play_and_save(tmp_path, store, iv, [5] * N)
    other = store.create_interview(profile())
    open_round, _ = store.start_theory_round(iv, draft())
    cases = [
        (iv, "rnd_nonsense", RoundType.TECHNICAL, RefusalReason.UNKNOWN),
        (other, rnd.round_id, RoundType.TECHNICAL, RefusalReason.WRONG_INTERVIEW),
        (iv, rnd.round_id, RoundType.BEHAVIOURAL, RefusalReason.WRONG_ROUND_TYPE),
        (iv, open_round.round_id, RoundType.TECHNICAL, RefusalReason.NOT_COMPLETED),
    ]
    for interview_id, round_id, next_type, reason in cases:
        with pytest.raises(RoundIdRefused) as err:
            store.unlock_next_round(interview_id, round_id, next_type)
        assert err.value.reason == reason
    store.check_round_id(iv, rnd.round_id)  # the good one still works


def test_ids_expire_exactly_at_the_ttl(env):
    tmp_path, store, iv = env
    rnd = play_and_save(tmp_path, store, iv, [5] * N)
    done = store.get_result(rnd.round_id).created_at
    store.check_round_id(iv, rnd.round_id, now=done + TTL - timedelta(seconds=1))
    with pytest.raises(RoundIdRefused) as err:
        store.unlock_next_round(iv, rnd.round_id, now=done + TTL)
    assert err.value.reason == RefusalReason.EXPIRED


def test_an_id_can_be_used_once_even_from_another_process(env):
    tmp_path, store, iv = env
    rnd = play_and_save(tmp_path, store, iv, [5] * N)
    store.unlock_next_round(iv, rnd.round_id)
    with pytest.raises(RoundIdRefused) as err:
        Store(tmp_path / "app.db").unlock_next_round(iv, rnd.round_id)
    assert err.value.reason == RefusalReason.ALREADY_USED


def test_a_refusal_changes_nothing(env):
    tmp_path, store, iv = env
    rnd = play_and_save(tmp_path, store, iv, [4] * 9 + [3])
    with pytest.raises(RoundIdRefused):
        store.unlock_next_round(iv, rnd.round_id)
    with store._read() as c:
        assert c.execute("SELECT COUNT(*) FROM rounds").fetchone()[0] == 1


def test_a_retake_is_a_new_round_with_new_questions(env):
    tmp_path, store, iv = env
    first = play_and_save(tmp_path, store, iv, [3] * N)
    second, bank = store.start_theory_round(iv, draft())
    assert second.round_id != first.round_id and second.previous_round_id is None
    assert bank.round_id == second.round_id


def test_unknown_interview_and_wrong_schema_version(env, tmp_path):
    _, store, _ = env
    with pytest.raises(NotFoundError):
        store.start_theory_round("iv_missing", draft())
    with store._write() as c:
        c.execute("PRAGMA user_version = 99")
    with pytest.raises(RuntimeError, match="schema version"):
        Store(tmp_path / "app.db")

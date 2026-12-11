import pytest  # test framework

from ai_interviewer.config import settings  # limits
from ai_interviewer.graph import (
    InterviewRunner,
    RoundAlreadyStartedError,
    StaleSubmissionError,
    make_checkpointer,
)  # code under test
from ai_interviewer.schemas import (
    EvaluationDraft,
    QuestionBank,
    QuestionBankDraft,
    QuestionDraft,
)  # validated models

N = settings.QUESTION_COUNT  # ten questions


def make_bank(round_id="rnd_1"):  # a valid question bank
    qs = [
        QuestionDraft(
            text=f"Question number {i} about an interesting topic?",
            topic=f"topic {i}",
            difficulty="easy",
            core=i < 3,
            rubric_points=[f"point a{i} here", f"point b{i} here", f"point c{i} here"],
            source_chunk_ids=[f"c_{i}"],
        )
        for i in range(N)
    ]  # ten questions
    return QuestionBank.from_draft(QuestionBankDraft(questions=qs), round_id)  # numbered bank


class FakeEvaluator:  # records every call and returns a predictable score
    def __init__(
        self, fail_on_call=None, followup=False
    ):  # optional failure and follow-up behaviour
        self.calls, self.fail_on_call, self.followup = [], fail_on_call, followup  # state

    def __call__(self, question, answer):  # the evaluator interface
        self.calls.append((question["index"], answer))  # record it
        if self.fail_on_call == len(self.calls):  # simulate a provider failure once
            raise RuntimeError("provider down")  # the error
        return EvaluationDraft(
            rubric_hits=[0],
            score=3,
            evidence="a quote",
            summary=f"summary {question['index']}",
            needs_followup=self.followup,
            followup_reason="vague" if self.followup else "",
        )  # a valid evaluation


def runner(tmp_path, evaluator=None, name="cp.db"):  # a runner on a SQLite file
    ev = evaluator or FakeEvaluator()  # default fake
    return InterviewRunner(ev, make_checkpointer(tmp_path / name)), ev  # runner and its evaluator


def play(r, round_id="rnd_1", count=N):  # start a round and answer everything
    step = r.start(round_id, "junior", make_bank(round_id))  # introduction
    step = r.submit(round_id, "Hi, I am a candidate.")  # candidate introduces themselves
    for i in range(count):  # every question
        assert step.kind == "question" and step.payload["index"] == i  # in order
        step = r.submit(round_id, f"answer {i}", question_index=i)  # answer it
    return step  # the final step


def test_full_round(tmp_path):  # the normal case
    r, ev = runner(tmp_path)  # a runner
    first = r.start("rnd_1", "junior", make_bank())  # begin
    assert (
        first.kind == "intro"
        and "junior-level" in first.payload["message"]
        and f"{N} questions" in first.payload["message"]
    )  # the introduction
    final = play(runner(tmp_path, name="other.db")[0])  # a whole round on a fresh database
    assert final.kind == "finished" and final.payload["done"] is True  # finished
    assert (
        len(final.payload["answers"]) == N and len(final.payload["evaluations"]) == N
    )  # everything recorded
    assert (
        final.payload["transcript"][1]["text"] == "Hi, I am a candidate."
    )  # the candidate's introduction was kept
    assert final.payload["transcript"][-1]["role"] == "interviewer"  # ends with the closing line


def test_every_answer_is_scored_once_with_its_own_question(tmp_path):  # no double scoring
    r, ev = runner(tmp_path)  # a runner
    play(r)  # a whole round
    assert ev.calls == [
        (i, f"answer {i}") for i in range(N)
    ]  # exactly one call per question, in order


def test_empty_answer_is_a_zero_and_costs_no_llm_call(tmp_path):  # skipped questions
    r, ev = runner(tmp_path)  # a runner
    r.start("rnd_1", "junior", make_bank())  # begin
    r.submit("rnd_1", "Hello")  # introduction
    step = r.submit("rnd_1", "   ", question_index=0)  # a blank answer
    assert ev.calls == [] and step.payload["index"] == 1  # no evaluator call, on to question 1
    state = r.graph.get_state(r._config("rnd_1")).values  # the saved state
    assert (
        state["evaluations"][0]["evaluation"]["score"] == settings.MIN_SCORE_SCALE
        and state["answers"][0]["skipped"] is True
    )  # recorded as a zero


def test_restart_in_the_middle_gives_the_same_result(tmp_path):  # the M6 done-when
    whole, _ = runner(tmp_path, name="whole.db")  # an uninterrupted run
    expected = play(whole).payload  # its result
    a, _ = runner(tmp_path, name="split.db")  # the interrupted run
    a.start("rnd_1", "junior", make_bank())  # begin
    a.submit("rnd_1", "Hi, I am a candidate.")  # introduction
    for i in range(4):  # four answers
        a.submit("rnd_1", f"answer {i}", question_index=i)  # answer them
    b, ev_b = runner(tmp_path, name="split.db")  # a brand-new process on the same file
    step = b.current("rnd_1")  # where were we?
    assert step.kind == "question" and step.payload["index"] == 4  # waiting for question 4
    for i in range(4, N):  # carry on
        step = b.submit("rnd_1", f"answer {i}", question_index=i)  # answer the rest
    assert (
        step.payload["answers"] == expected["answers"]
        and step.payload["evaluations"] == expected["evaluations"]
    )  # identical result
    assert [c[0] for c in ev_b.calls] == list(
        range(4, N)
    )  # the new process scored only what was left


def test_evaluator_failure_can_be_retried_without_asking_again(tmp_path):  # provider outage
    ev = FakeEvaluator(fail_on_call=2)  # the second scoring fails once
    r, _ = runner(tmp_path, ev)  # a runner
    r.start("rnd_1", "junior", make_bank())  # begin
    r.submit("rnd_1", "Hello")  # introduction
    r.submit("rnd_1", "answer 0", question_index=0)  # fine
    with pytest.raises(RuntimeError, match="provider down"):  # question 1's scoring fails
        r.submit("rnd_1", "answer 1", question_index=1)  # the failure surfaces
    step = r.retry("rnd_1")  # try again
    assert (
        step.kind == "question" and step.payload["index"] == 2
    )  # moved on, the candidate was not asked again
    assert [c[0] for c in ev.calls] == [
        0,
        1,
        1,
    ]  # question 1 was scored twice (failed, then succeeded), question 0 once
    state = r.graph.get_state(r._config("rnd_1")).values  # saved state
    assert len(state["answers"]) == 2 and len(state["evaluations"]) == 2  # nothing duplicated


def test_double_submission_is_rejected(tmp_path):  # a double click or an old tab
    r, _ = runner(tmp_path)  # a runner
    r.start("rnd_1", "junior", make_bank())  # begin
    r.submit("rnd_1", "Hello")  # introduction
    r.submit("rnd_1", "answer 0", question_index=0)  # accepted
    with pytest.raises(
        StaleSubmissionError, match="waiting for question 1"
    ):  # the same answer again
        r.submit("rnd_1", "answer 0", question_index=0)  # refused
    assert r.current("rnd_1").payload["index"] == 1  # nothing changed


def test_submit_after_finish_is_rejected(tmp_path):  # nothing left to answer
    r, _ = runner(tmp_path)  # a runner
    play(r)  # finish the round
    with pytest.raises(StaleSubmissionError, match="already finished"):  # too late
        r.submit("rnd_1", "one more")  # refused


def test_start_twice_is_rejected(tmp_path):  # a round cannot be restarted
    r, _ = runner(tmp_path)  # a runner
    r.start("rnd_1", "junior", make_bank())  # begin
    with pytest.raises(RoundAlreadyStartedError):  # second start
        r.start("rnd_1", "junior", make_bank())  # refused


def test_oversized_answer_is_rejected_and_state_is_unchanged(tmp_path):  # basic input check
    r, _ = runner(tmp_path)  # a runner
    r.start("rnd_1", "junior", make_bank())  # begin
    r.submit("rnd_1", "Hello")  # introduction
    with pytest.raises(ValueError, match="too long"):  # far too long
        r.submit("rnd_1", "x" * (settings.MAX_ANSWER_CHARS + 1), question_index=0)  # refused
    assert r.current("rnd_1").payload["index"] == 0  # still waiting for question 0


def test_current_is_read_only_and_repeatable(tmp_path):  # page refreshes
    r, ev = runner(tmp_path)  # a runner
    r.start("rnd_1", "junior", make_bank())  # begin
    assert (
        r.current("rnd_1") == r.current("rnd_1") and r.current("rnd_1").kind == "intro"
    )  # same answer every time
    assert ev.calls == []  # reading never scores anything


def test_followups_stay_off_even_when_the_evaluator_asks(tmp_path):  # the Phase 1 switch
    ev = FakeEvaluator(followup=True)  # every evaluation asks for a follow-up
    r, _ = runner(tmp_path, ev)  # a runner
    final = play(r)  # a whole round
    assert final.kind == "finished" and len(ev.calls) == N  # no extra questions, one score each


def test_two_rounds_do_not_interfere(tmp_path):  # separate thread IDs
    r, _ = runner(tmp_path)  # one runner
    r.start("rnd_a", "junior", make_bank("rnd_a"))  # round A
    r.start("rnd_b", "mid", make_bank("rnd_b"))  # round B
    r.submit("rnd_a", "Hello A")  # introduction A
    assert (
        r.current("rnd_a").kind == "question" and r.current("rnd_b").kind == "intro"
    )  # B did not move

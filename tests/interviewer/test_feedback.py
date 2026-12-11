import json

import pytest

from ai_interviewer.graph import InterviewRunner, StaleSubmissionError, make_checkpointer

from .test_graph import FakeEvaluator, make_bank, play

REPLY = {"pros": ["clear"], "cons": ["shallow"], "improvement_areas": ["voting"]}


class Writer:
    def __init__(self, fail_first=False):
        self.prompts, self.fail_first = [], fail_first

    def invoke(self, messages):
        self.prompts.append(messages[1].content)
        if self.fail_first and len(self.prompts) == 1:
            raise RuntimeError("provider down")
        return json.dumps(REPLY)


def make_runner(tmp_path, writer, evaluator=None):
    from ai_interviewer.feedback import make_reporter

    return InterviewRunner(
        evaluator or FakeEvaluator(), make_checkpointer(tmp_path / "cp.db"), make_reporter(writer)
    )


def test_round_ends_with_a_result_and_no_raw_answers_in_the_prompt(tmp_path):
    writer = Writer()
    final = play(make_runner(tmp_path, writer))
    result = final.payload["result"]
    assert result["weighted_total"] == 0.6 and result["core_failed"] is False
    assert result["feedback"] == REPLY and result["round_id"] == "rnd_1"
    assert "summary 0" in writer.prompts[0] and "answer 0" not in writer.prompts[0]


def test_feedback_failure_is_reported_and_retried_without_rescoring(tmp_path):
    evaluator = FakeEvaluator()
    r = make_runner(tmp_path, Writer(fail_first=True), evaluator)
    with pytest.raises(RuntimeError):
        play(r)
    assert r.current("rnd_1").kind == "failed"
    assert r.retry("rnd_1").payload["result"]["feedback"] == REPLY
    assert len(evaluator.calls) == 10


def test_a_failed_evaluation_is_not_reported_as_finished(tmp_path):
    r = make_runner(tmp_path, Writer(), FakeEvaluator(fail_on_call=1))
    r.start("rnd_1", "junior", make_bank())
    r.submit("rnd_1", "Hello")
    with pytest.raises(RuntimeError):
        r.submit("rnd_1", "answer 0", question_index=0)
    assert r.current("rnd_1").kind == "failed"
    with pytest.raises(StaleSubmissionError, match="retry"):
        r.submit("rnd_1", "again")
    assert r.retry("rnd_1").payload["index"] == 1

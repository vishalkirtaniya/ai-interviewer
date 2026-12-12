import dataclasses

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

import ai_interviewer.budget as budget_module
from ai_interviewer.budget import budget_scope, usage_handler
from ai_interviewer.graph import InterviewRunner, make_checkpointer
from ai_interviewer.schemas import EvaluationDraft
from ai_interviewer.store import BudgetExceededError, Store

from .test_graph import make_bank


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "app.db")


def fake(store, role="evaluator", replies=None, usage=None):
    handler = usage_handler(role, "test-model", store)
    if usage is None:
        return FakeListChatModel(responses=replies or ["ok"] * 50, callbacks=[handler])
    msgs = iter(AIMessage(content="ok", usage_metadata=usage) for _ in range(50))
    return GenericFakeChatModel(messages=msgs, callbacks=[handler])


def ask(model):
    return model.invoke([HumanMessage(content="hello there")])


def test_calls_are_counted_by_role_with_tokens_and_latency(store):
    usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
    judge, writer = fake(store, "evaluator", usage=usage), fake(store, "feedback", usage=usage)
    with budget_scope("rnd_a"):
        ask(judge), ask(judge), ask(writer)
    u = store.usage("rnd_a")
    assert (u.calls, u.errors, u.total_tokens, u.estimated_calls) == (3, 0, 360, 0)
    by = {r.role: r for r in u.by_role}
    assert by["evaluator"].calls == 2 and by["evaluator"].prompt_tokens == 200
    assert by["feedback"].completion_tokens == 20 and by["feedback"].avg_latency_ms >= 0


def test_missing_token_counts_are_estimated_and_flagged(store):
    with budget_scope("rnd_a"):
        ask(fake(store, replies=["x" * 400]))
    u = store.usage("rnd_a")
    assert u.estimated_calls == 1 and u.total_tokens > 100  # 400 reply characters is about 100


def test_call_budget_refuses_before_the_model_is_called(store):
    model = fake(store)
    with budget_scope("rnd_a", max_calls=2):
        ask(model), ask(model)
        with pytest.raises(BudgetExceededError) as err:
            ask(model)
    assert err.value.kind == "call" and (err.value.used, err.value.limit) == (2, 2)
    assert model.i == 2  # the third call never reached the model
    assert store.usage("rnd_a").calls == 2  # and a refusal is not recorded as a call


def test_token_budget_stops_the_next_call(store):
    usage = {"input_tokens": 60, "output_tokens": 40, "total_tokens": 100}
    model = fake(store, usage=usage)
    with budget_scope("rnd_a", max_tokens=150):
        ask(model), ask(model)  # 200 used; the second call started at 100, under the limit
        with pytest.raises(BudgetExceededError) as err:
            ask(model)
    assert err.value.kind == "token"


def test_failed_calls_stay_counted(store):
    class Broken(FakeListChatModel):
        def _call(self, *a, **k):
            raise RuntimeError("provider down")

    model = Broken(responses=["x"], callbacks=[usage_handler("evaluator", "m", store)])
    with budget_scope("rnd_a", max_calls=1):
        with pytest.raises(RuntimeError, match="provider down"):
            ask(model)
        with pytest.raises(BudgetExceededError):
            ask(model)
    u = store.usage("rnd_a")
    assert u.calls == 1 and u.errors == 1


def test_scopes_are_separate_and_unscoped_calls_are_recorded_not_limited(store):
    model = fake(store)
    with budget_scope("rnd_a", max_calls=1):
        ask(model)
    with budget_scope("rnd_b", max_calls=1):
        ask(model)
    ask(model), ask(model)  # no scope active
    assert store.usage("rnd_a").calls == 1 and store.usage("rnd_b").calls == 1
    assert store.usage("unscoped").calls == 2


def test_usage_survives_a_restart_so_the_budget_cannot_be_reset(store, tmp_path):
    with budget_scope("rnd_a", max_calls=2):
        ask(fake(store)), ask(fake(store))
    reopened = Store(tmp_path / "app.db")
    with budget_scope("rnd_a", max_calls=2), pytest.raises(BudgetExceededError):
        ask(fake(reopened))


class LlmEvaluator:  # an evaluator that really calls a (fake) model, like M7's does
    def __init__(self, model):
        self.model = model

    def __call__(self, question, answer):
        ask(self.model)
        return EvaluationDraft(
            rubric_hits=[0], score=3, evidence="a quote", summary="ok", needs_followup=False
        )


def with_round_budget(monkeypatch, calls):
    patched = dataclasses.replace(budget_module.settings, ROUND_CALL_BUDGET=calls)
    monkeypatch.setattr(budget_module, "settings", patched)


def test_the_runner_counts_every_evaluation_against_its_round_and_enforces_the_budget(
    store, tmp_path, monkeypatch
):
    with_round_budget(monkeypatch, 4)
    runner = InterviewRunner(LlmEvaluator(fake(store)), make_checkpointer(tmp_path / "cp.db"))
    runner.start("rnd_1", "junior", make_bank("rnd_1"))
    runner.submit("rnd_1", "Hi")
    for i in range(4):
        runner.submit("rnd_1", f"answer {i}", question_index=i)
    with pytest.raises(BudgetExceededError):
        runner.submit("rnd_1", "answer 4", question_index=4)
    assert store.usage("rnd_1").calls == 4
    assert runner.current("rnd_1").kind == "failed"  # the answer is saved, scoring is waiting

    with_round_budget(monkeypatch, 25)
    step = runner.retry("rnd_1")  # a raised budget resumes the same round
    assert step.kind == "question" and step.payload["index"] == 5
    assert store.usage("rnd_1").calls == 5

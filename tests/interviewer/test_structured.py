import pytest  # test framework
from langchain_core.messages import AIMessage  # reply type

from ai_interviewer.schemas import JobProfileDraft  # a real schema to validate against
from ai_interviewer.structured import (
    StructuredOutputError,
    extract_json,
    invoke_structured,
)  # code under test

GOOD = '{"level": "junior", "confidence": 0.8, "evidence": ["0-2 years"], "topics": ["building retrieval augmented generation chatbots"], "must_haves": []}'  # a valid reply


class FakeChat:  # a stand-in chat model that plays back scripted replies
    def __init__(self, *replies):  # the replies, in order
        self.replies, self.calls = list(replies), []  # remember them and every conversation sent

    def invoke(self, messages):  # same method name as a real LangChain chat model
        self.calls.append(list(messages))  # record what was sent
        return AIMessage(content=self.replies.pop(0))  # the next scripted reply


def test_valid_first_reply():  # the normal case
    model = FakeChat(GOOD)  # one good reply
    assert (
        invoke_structured(model, "sys", "user", JobProfileDraft).level.value == "junior"
        and len(model.calls) == 1
    )  # one call only


def test_fenced_json_and_chatter_are_accepted():  # models often wrap JSON in fences
    model = FakeChat(
        "Sure! Here you go:\n```json\n" + GOOD + "\n```\nHope that helps."
    )  # wrapped reply
    assert invoke_structured(model, "s", "u", JobProfileDraft).confidence == 0.8  # still parsed


def test_invalid_reply_is_retried_with_the_exact_errors():  # the retry loop feeds back what was wrong
    bad = GOOD.replace(
        '"building retrieval augmented generation chatbots"', '"rag"'
    )  # a one-word topic breaks the schema
    model = FakeChat(bad, GOOD)  # bad first, then good
    result = invoke_structured(model, "s", "u", JobProfileDraft)  # run
    assert (
        result.topics == ["building retrieval augmented generation chatbots"]
        and len(model.calls) == 2
    )  # fixed on the second call
    feedback = model.calls[1][-1].content  # the correction message
    assert (
        "descriptive phrase" in feedback and "topics" in feedback
    )  # it quotes the real validation error


def test_gives_up_after_retries():  # a model that never complies
    model = FakeChat("not json", "still not json", "nope")  # three bad replies
    with pytest.raises(StructuredOutputError, match="3 attempts"):  # clear failure
        invoke_structured(
            model, "s", "u", JobProfileDraft, max_retries=2
        )  # first try plus two retries
    assert len(model.calls) == 3  # exactly three calls, no more


def test_extract_json_rejects_text_without_an_object():  # nothing to parse
    with pytest.raises(ValueError, match="no JSON object"):  # specific message
        extract_json("I cannot do that")  # no braces


def test_extra_check_problems_trigger_a_retry_with_the_problem_text():  # checks the schema cannot express
    better = GOOD.replace('"confidence": 0.8', '"confidence": 0.9')  # an acceptable second reply
    model = FakeChat(GOOD, better)  # first reply fails the check
    check = lambda obj: (
        ["the model is not confident enough"] if obj.confidence < 0.85 else []
    )  # a custom rule
    result = invoke_structured(model, "s", "u", JobProfileDraft, check=check)  # run
    assert result.confidence == 0.9 and len(model.calls) == 2  # fixed on the second call
    assert (
        "not confident enough" in model.calls[1][-1].content
    )  # the problem was shown to the model

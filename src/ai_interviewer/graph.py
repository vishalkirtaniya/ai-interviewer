import sqlite3  # the checkpoint database
from collections.abc import Callable  # type hint for the evaluator
from dataclasses import dataclass  # simple result container
from pathlib import Path  # file paths
from typing import Any, TypedDict  # state typing

from langgraph.checkpoint.sqlite import SqliteSaver  # saves the interview after every step
from langgraph.graph import END, START, StateGraph  # builds the state machine
from langgraph.types import Command, interrupt  # pause for the candidate, and resume

from ai_interviewer.config import settings  # limits and switches
from ai_interviewer.schemas import EvaluationDraft, QuestionBank, RoundResult  # validated models
from ai_interviewer.budget import round_scope
from ai_interviewer.logging_utils import log_call

INTRO = (  # the interviewer's opening, written by us so it costs no LLM call
    "Hello, I'm your AI interviewer today. This is a {level}-level theory round with {n} questions. "
    "Answer in your own words, there are no trick questions. Before we start, please introduce yourself briefly: "
    "your name, your background, and the kind of role you are looking for."
)
OUTRO = (
    "That was the last question. Thank you! I'm preparing your feedback now."  # the closing line
)

Reporter = Callable[[dict], RoundResult]

Evaluator = Callable[
    [dict, str], EvaluationDraft
]  # (question as a dict, answer text) -> evaluation. M7 provides the real one


class StaleSubmissionError(
    RuntimeError
):  # an answer arrived for a question that is no longer the current one
    pass  # nothing to add


class RoundAlreadyStartedError(RuntimeError):  # start was called twice for the same round
    pass  # nothing to add


class InterviewState(
    TypedDict, total=False
):  # everything the interview remembers (plain data, so it saves cleanly)
    round_id: str  # which round this is
    level: str  # junior, mid or senior
    questions: list[dict]  # the questions, with rubrics
    index: int  # the next question to ask
    answers: list[dict]  # {"index", "text", "skipped"}
    evaluations: list[dict]  # {"index", "evaluation"}
    transcript: list[dict]  # {"role", "text"}, for the reviewer and the feedback
    done: bool  # True when every question has been answered and scored
    result: dict


def questions_to_state(bank: QuestionBank) -> list[dict]:  # stored questions -> plain dicts
    return [
        {"index": q.index, **q.draft.model_dump(mode="json")} for q in bank.questions
    ]  # index plus the question content


def _clean_answer(value: Any) -> str:  # the text the candidate sent
    return str(value or "").strip()  # empty string means "no answer"


def intro(state: InterviewState) -> dict:  # both sides introduce themselves
    greeting = INTRO.format(level=state["level"], n=len(state["questions"]))  # the opening line
    reply = _clean_answer(
        interrupt({"type": "intro", "message": greeting})
    )  # pause until the candidate introduces themselves
    return {
        "index": 0,
        "answers": [],
        "evaluations": [],  # start counting
        "transcript": [
            {"role": "interviewer", "text": greeting},
            {"role": "candidate", "text": reply or "(no introduction)"},
        ],
    }  # keep both sides


def ask(state: InterviewState) -> dict:  # ask the next question and wait
    q = state["questions"][state["index"]]  # the current question
    reply = _clean_answer(
        interrupt(
            {
                "type": "question",
                "index": q["index"],
                "total": len(state["questions"]),
                "text": q["text"],
            }
        )
    )  # pause for the answer
    return {
        "answers": [
            *state["answers"],
            {"index": q["index"], "text": reply, "skipped": not reply},
        ],  # remember the answer
        "transcript": [
            *state["transcript"],
            {"role": "interviewer", "text": q["text"]},
            {"role": "candidate", "text": reply or "(no answer)"},
        ],
    }  # and the conversation


def make_evaluate(
    evaluator: Evaluator,
) -> Callable[[InterviewState], dict]:  # builds the scoring step around any evaluator
    def evaluate(state: InterviewState) -> dict:  # score the answer just given
        answer = state["answers"][-1]  # the latest answer
        question = state["questions"][answer["index"]]  # its question
        if answer["skipped"]:  # nothing to score, and no LLM call is spent
            ev = EvaluationDraft(
                rubric_hits=[],
                score=settings.MIN_SCORE_SCALE,
                evidence="",
                summary="No answer was given.",
                needs_followup=False,
            )  # a zero
        else:  # a real answer
            ev = evaluator(question, answer["text"])  # M7's evaluator, or a fake in tests
        return {
            "evaluations": [
                *state["evaluations"],
                {"index": question["index"], "evaluation": ev.model_dump(mode="json")},
            ],
            "index": state["index"] + 1,
        }  # save it and move on

    return evaluate  # the finished step


def route_after_evaluation(state: InterviewState) -> str:  # decide what comes next
    last = state["evaluations"][-1]["evaluation"]  # the latest evaluation
    if (
        settings.FOLLOWUPS_ENABLED and last["needs_followup"]
    ):  # the follow-up hook, switched off in Phase 1
        return "followup"  # not built yet
    return (
        "ask" if state["index"] < len(state["questions"]) else "finish"
    )  # next question, or the end


def followup(state: InterviewState) -> dict:  # placeholder for the reviewer-triggered follow-up
    raise NotImplementedError(
        "follow-up questions are not built yet; keep FOLLOWUPS_ENABLED false"
    )  # fail loudly if someone turns it on early


def finish(state: InterviewState) -> dict:  # the round is over
    return {
        "done": True,
        "transcript": [*state["transcript"], {"role": "interviewer", "text": OUTRO}],
    }  # mark it done and say goodbye


def make_report(reporter: Reporter) -> Callable[[InterviewState], dict]:
    def report(state: InterviewState) -> dict:
        return {"result": reporter(dict(state)).model_dump(mode="json")}

    return report


def build_graph(
    evaluator: Evaluator, checkpointer, reporter: Reporter | None = None
):  # assemble the state machine
    g = StateGraph(InterviewState)  # a graph over our state
    g.add_node("intro", intro)  # both sides introduce themselves
    g.add_node("ask", ask)  # ask a question and wait
    g.add_node("evaluate", make_evaluate(evaluator))  # score the answer
    g.add_node("followup", followup)  # switched off
    g.add_node("finish", finish)  # wrap up
    g.add_edge(START, "intro")  # begin with the introductions
    g.add_edge("intro", "ask")  # then the first question
    g.add_edge("ask", "evaluate")  # every answer is scored
    g.add_conditional_edges(
        "evaluate", route_after_evaluation, ["ask", "followup", "finish"]
    )  # next question, follow-up (off) or the end
    g.add_edge("followup", "ask")  # after a follow-up, carry on
    if reporter:
        g.add_node("report", make_report(reporter))
        g.add_edge("finish", "report")
        g.add_edge("report", END)
    else:
        g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)  # saves progress after every step


def make_checkpointer(path: Path | str) -> SqliteSaver:  # a SQLite file that survives restarts
    Path(path).parent.mkdir(parents=True, exist_ok=True)  # make sure the folder exists
    return SqliteSaver(
        sqlite3.connect(str(path), check_same_thread=False)
    )  # one connection, usable from server threads


@dataclass(frozen=True)  # read-only result
class Step:  # what the client should show next
    kind: str  # "intro", "question" or "finished"
    payload: dict  # the message, or the final state when finished


class InterviewRunner:  # the simple interface the API will use
    def __init__(
        self, evaluator: Evaluator, checkpointer, reporter: Reporter | None = None
    ):  # one runner per process
        self.graph = build_graph(evaluator, checkpointer, reporter)  # the compiled state machine

    @staticmethod
    def _config(round_id: str) -> dict:  # each round is its own saved conversation
        return {"configurable": {"thread_id": round_id}}  # the round ID doubles as the thread ID

    def _step(self, round_id: str) -> Step:  # what is the interview waiting for right now?
        snap = self.graph.get_state(self._config(round_id))  # the saved state
        pending = [
            i.value for task in snap.tasks for i in task.interrupts
        ]  # questions waiting for an answer
        if pending:  # the interview is paused, waiting for the candidate
            return Step(pending[0]["type"], pending[0])  # intro or question
        if snap.next:
            return Step("failed", {"step": snap.next[0]})
        return Step("finished", dict(snap.values))  # nothing left to do

    def current(
        self, round_id: str
    ) -> Step:  # safe to call any time, for example after a page refresh
        return self._step(round_id)  # reads only

    @log_call
    def start(
        self, round_id: str, level: str, bank: QuestionBank
    ) -> Step:  # begin a round and return the introduction
        if self.graph.get_state(
            self._config(round_id)
        ).values:  # something is already saved under this ID
            raise RoundAlreadyStartedError(f"round {round_id} was already started")  # refuse
        self.graph.invoke(
            {"round_id": round_id, "level": level, "questions": questions_to_state(bank)},
            self._config(round_id),
        )  # runs until the first pause
        return self._step(round_id)  # the introduction

    @log_call
    def submit(
        self, round_id: str, text: str, question_index: int | None = None
    ) -> Step:  # give the candidate's answer
        if len(text) > settings.MAX_ANSWER_CHARS:  # far too long
            raise ValueError(
                f"the answer is too long ({len(text)} characters, the limit is {settings.MAX_ANSWER_CHARS})"
            )  # state stays unchanged
        now = self._step(round_id)  # what is the interview waiting for?
        if now.kind == "finished":  # nothing to answer
            raise StaleSubmissionError("this round is already finished")  # refuse
        if now.kind == "failed":
            raise StaleSubmissionError("the last step failed; call retry() first")
        if (
            question_index is not None and now.payload.get("index") != question_index
        ):  # a double click or an old tab
            raise StaleSubmissionError(
                f"the interview is waiting for question {now.payload.get('index')}, not {question_index}"
            )  # refuse
        with round_scope(round_id):
            self.graph.invoke(
                Command(resume=text), self._config(round_id)
            )  # resume: scores the answer, then asks the next question
        return self._step(round_id)  # what comes next

    @log_call
    def retry(
        self, round_id: str
    ) -> Step:  # continue after a failed step, for example an evaluator error
        with round_scope(round_id):
            self.graph.invoke(
                None, self._config(round_id)
            )  # re-runs the failed step from the last saved point
        return self._step(round_id)  # what comes next

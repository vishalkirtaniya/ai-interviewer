"""
M7: aggregate a round. Plain Python, no LLM and no LangChain
"""

from dataclasses import dataclass
from ai_interviewer.config import settings
from ai_interviewer.enums import Difficulty
from ai_interviewer.schemas import EvaluationDraft


@dataclass(frozen=True)
class ScoreCard:
    weighted_total: float
    core_failed: bool
    failed_core_indexes: tuple[int, ...]


def aggregate(questions: list[dict], evaluations: list[dict]) -> ScoreCard:
    """
    questions and evaluations have the shapes stored in the interview state.
    """
    if not questions:
        raise ValueError("there are no questions to score")
    by_index: dict[int, EvaluationDraft] = {}
    for item in evaluations:
        if item["index"] in by_index:
            raise ValueError(f"question {item['index']} was scored twice")
        by_index[item["index"]] = EvaluationDraft.model_validate(item["evaluation"])

    expected = {q["index"] for q in questions}
    if set(by_index) != expected:
        raise ValueError(
            f"evaluations do not match the question: missing {sorted(expected - set(by_index))}, "
            f"unknown {sorted(set(by_index) - expected)}"
        )

    earned = possible = 0
    failed_core = []
    for q in questions:
        weight = settings.DIFFICULTY_WEIGHTS[Difficulty(q["difficulty"])]
        score = by_index[q["index"]].score
        earned += weight * (score - settings.MIN_SCORE_SCALE)
        possible += weight * (settings.MAX_SCORE_SCALE - settings.MIN_SCORE_SCALE)
        if q["core"] and score == settings.MIN_SCORE_SCALE:
            failed_core.append(q["index"])

    return ScoreCard(
        weighted_total=earned / possible,
        core_failed=settings.CORE_ZERO_FAILS and bool(failed_core),
        failed_core_indexes=tuple(failed_core),
    )

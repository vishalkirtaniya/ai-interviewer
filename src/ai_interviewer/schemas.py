import secrets
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import settings
from .enums import Difficulty, Level, LevelSource, RoundStatus, RoundType


# Helpers
def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_urlsafe(12)}"  # token_urlsafe is cryptographically random


def _check_text_list(items: list[str], field_name: str) -> list[str]:
    seen: set[str] = set()
    for item in items:
        key = item.strip().casefold()
        if not key:
            raise ValueError(f"{field_name} must not contain blank items")
        if key in seen:
            raise ValueError(f"{field_name} must not contain duplicates, got '{item}' twice")
        seen.add(key)
    return items


# Base classes
class DraftModel(BaseModel):
    # base for everything the LLM must produce
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    # rejects unknown fields, and trim strings


class FrozenModel(DraftModel):
    # base for records that must never change after creation
    model_config = ConfigDict(frozen=True)


class StoredModel(FrozenModel):
    # base for top-level records saved to the database
    schema_version: int = Field(default=settings.SCHEMA_VERSION)
    created_at: datetime = Field(default_factory=_utc_now)


# Job Profile:
class JobProfileDraft(DraftModel):
    level: Level = Field(description="Interview level: junior, mid or senior")
    confidence: float = Field(
        ge=0, le=1, description="How sure you are about the level, from 0 to 1"
    )
    evidence: list[str] = Field(
        description="Short phrases from the job description that justify the level"
    )
    topics: list[str] = Field(
        description="Main technical topics the job needs, at least one. Each topic is a descriptive phrase of 4 to 10 words, for example 'Docker containers for deploying AI applications', never a single keyword"
    )  # descriptive phrases search far better than keywords
    must_haves: list[str] = Field(
        default_factory=list, description="Explicit must-have skills; may be empty"
    )

    @field_validator("evidence", "must_haves")
    @classmethod
    def _lists_are_clean(cls, value: list[str], info) -> list[str]:
        return _check_text_list(value, info.field_name)

    @field_validator("topics")  # topics need an extra rule
    @classmethod  # class method again
    def _topics_not_empty(
        cls, value: list[str]
    ) -> list[str]:  # at least one topic, each a real phrase
        if not value:  # empty list
            raise ValueError("topics must have at least one item")  # specific message
        _check_text_list(value, "topics")  # no blanks, no duplicates
        for topic in value:  # check each phrase
            if not 3 <= len(topic.split()) <= 12:  # too short searches badly, too long is noise
                raise ValueError(
                    f"each topic must be a descriptive phrase of 3 to 12 words, got '{topic}'"
                )  # specific message for the retry loop
        return value  # valid

    @model_validator(mode="after")
    def _confident_needs_evidence(self) -> "JobProfileDraft":
        if self.confidence >= settings.HIGH_LEVEL_CONFIDENCE and not self.evidence:
            raise ValueError("evidence is required when confidence is high")
        return self


class JobProfile(StoredModel):
    profile_id: str = Field(default_factory=lambda: _new_id("jp"))
    level_source: LevelSource  # who decided the level
    profile: JobProfileDraft  # the validated LLM output


# Questions


class QuestionDraft(DraftModel):
    text: str = Field(
        min_length=1,
        max_length=settings.MAX_QUESTION_CHARS,
        description="The question to ask the candidate",
    )
    topic: str = Field(min_length=1, description="Short topic name, for example 'self-consistency'")
    difficulty: Difficulty = Field(description="easy, medium or hard")
    core: bool = Field(
        description="True if a candidate at this level must know this: a zero here fails the round"
    )
    rubric_points: list[str] = Field(description="Key points a good answer should cover")
    source_chunk_ids: list[str] = Field(
        description="IDs of the source chunks this question is based on"
    )

    @field_validator("rubric_points")
    @classmethod
    def _rubric_sizes(cls, value: list[str]) -> list[str]:
        low, high = settings.MIN_RUBRIC_POINTS_PER_QUESTION, settings.MAX_RUBRIC_POINTS_PER_QUESTION
        if not low <= len(value) <= high:
            raise ValueError(f"rubric_points must have {low} to {high} items, got {len(value)}")
        return _check_text_list(value, "rubric_points")

    @field_validator("source_chunk_ids")
    @classmethod
    def _has_sources(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("source_chunk_ids must cite at least one chunk")
        return _check_text_list(value, "source_chunk_ids")


class QuestionBankDraft(DraftModel):
    questions: list[QuestionDraft] = Field(
        description=f"Exactly {settings.QUESTION_COUNT} distinct questions"
    )

    @field_validator("questions")
    @classmethod
    def _count_and_unique(cls, value: list[QuestionDraft]) -> list[QuestionDraft]:
        if len(value) != settings.QUESTION_COUNT:
            raise ValueError(f"questions must contain exactly {settings.QUESTION_COUNT}")
        texts = [q.text.casefold() for q in value]
        if len(set(texts)) != len(texts):
            raise ValueError("questions must not contain duplicate question text")
        return value


class Question(FrozenModel):
    index: int = Field(ge=0)
    draft: QuestionDraft


class QuestionBank(StoredModel):
    bank_id: str = Field(default_factory=lambda: _new_id("qb"))
    round_id: str = Field(min_length=1)
    questions: list[Question]

    @model_validator(mode="after")
    def _indexes_are_sequential(self) -> "QuestionBank":
        if [q.index for q in self.questions] != list(range(len(self.questions))):
            raise ValueError("question indexes must run 0..n-1 in order with no gaps")
        if len(self.questions) != settings.QUESTION_COUNT:
            raise ValueError(f"a question bank needs exactly {settings.QUESTION_COUNT} questions")
        return self

    @classmethod
    def from_draft(cls, draft: QuestionBankDraft, round_id: str) -> "QuestionBank":
        numbered = [Question(index=i, draft=q) for i, q in enumerate(draft.questions)]
        return cls(round_id=round_id, questions=numbered)


# Evaluation
class EvaluationDraft(DraftModel):
    rubric_hits: list[int] = Field(
        description="Zero-based indexes of the rubric points the answer covered"
    )
    score: int = Field(
        description=f"Integer score from {settings.MIN_SCORE_SCALE} to {settings.MAX_SCORE_SCALE}"
    )
    evidence: str = Field(
        max_length=settings.MAX_EVIDENCE_CHARS,
        description="short quote from the answer that supports the score",
    )
    summary: str = Field(
        min_length=1,
        max_length=settings.MAX_SUMMARY_CHARS,
        description="One-line summary of the answer",
    )
    needs_followup: bool = Field(description="True if the answer was too weak or vague to judge")
    followup_reason: str = Field(
        default="", description="Why a follow-up is needed; empty if not needed"
    )

    @field_validator("rubric_hits")
    @classmethod
    def _hits_valid(cls, value: list[int]) -> list[int]:
        if any(i < 0 for i in value):
            raise ValueError("rubric_hits must be zero or positive indexes")
        if len(set(value)) != len(value):
            raise ValueError("rubric_hits must not contain duplicates")
        return value

    @field_validator("score")
    @classmethod
    def _score_in_range(cls, value: int) -> int:
        low, high = settings.MIN_SCORE_SCALE, settings.MAX_SCORE_SCALE
        if not low <= value <= high:
            raise ValueError(f"score must be between {low} to {high}, got {value}")
        return value

    @model_validator(mode="after")
    def _consistency(self) -> "EvaluationDraft":
        if self.needs_followup and not self.followup_reason:
            raise ValueError("followup_reason is required when needs_followup is true")
        if self.score > settings.MIN_SCORE_SCALE and not self.evidence:
            raise ValueError("evidence is required when the score is above the minimum")
        return self

    @property
    def normalized_score(self) -> float:
        span = settings.MAX_SCORE_SCALE - settings.MIN_SCORE_SCALE

        return (self.score - settings.MIN_SCORE_SCALE) / span

    def check_against(self, question: QuestionDraft) -> None:
        size = len(question.rubric_points)
        bad = [i for i in self.rubric_hits if i >= size]
        if bad:
            raise ValueError(f"rubric_hits {bad} are outside the rubric, which has {size} points")


class Evaluation(StoredModel):
    evaluation_id: str = Field(default_factory=lambda: _new_id("ev"))
    round_id: str = Field(min_length=1)
    question_index: int = Field(ge=0)
    answer_text: str = Field(max_length=settings.MAX_ANSWER_CHARS)  # empty when skipped
    judge_model: str = Field(min_length=1)
    evaluation: EvaluationDraft

    @model_validator(mode="after")
    def _skipped_scores_zero(self) -> "Evaluation":
        if not self.answer_text and self.evaluation.score != settings.MIN_SCORE_SCALE:
            raise ValueError("a skipped answer must score the minimum")
        return self

    judge_model: str = Field(min_length=1)
    evaluation: EvaluationDraft


# Feedback and round result


class FeedbackDraft(DraftModel):
    pros: list[str] = Field(description="Strengths shown in the interview")
    cons: list[str] = Field(description="Weaknesses shown in the interview")
    improvement_areas: list[str] = Field(description="Specific topics to study next")

    @field_validator("pros", "cons", "improvement_areas")
    @classmethod
    def _lists_ok(cls, value: list[str], info) -> list[str]:
        if len(value) > settings.MAX_FEEDBACK_ITEMS:
            raise ValueError(
                f"{info.field_name} must have at most {settings.MAX_FEEDBACK_ITEMS} items, got {len(value)}"
            )
        return _check_text_list(value, info.field_name)

    @model_validator(mode="after")
    def _not_empty(self) -> "FeedbackDraft":
        if not self.pros and not self.cons:
            raise ValueError("feedback needs at least one pro or one con")
        return self


class RoundResult(StoredModel):
    result_id: str = Field(default_factory=lambda: _new_id("rr"))
    round_id: str = Field(min_length=1)
    weighted_total: float = Field(ge=0, le=1)
    core_failed: bool = False
    threshold: float = Field(default=settings.PASS_THRESHOLD, gt=0, le=1)
    feedback: FeedbackDraft

    @property
    def passed(self) -> bool:
        return self.weighted_total >= self.threshold and not self.core_failed


# Round
_ALLOWED_TRANSITIONS: dict[RoundStatus, set[RoundStatus]] = {
    RoundStatus.IN_PROGRESS: {RoundStatus.COMPLETED, RoundStatus.ABANDONED},
    RoundStatus.COMPLETED: set(),
    RoundStatus.ABANDONED: set(),
}


class Round(StoredModel):
    round_id: str = Field(default_factory=lambda: _new_id("rnd"))
    interview_id: str = Field(min_length=1)
    round_type: RoundType
    status: RoundStatus = RoundStatus.IN_PROGRESS
    previous_round_id: str | None = None

    @model_validator(mode="after")
    def _chain_rules(self) -> "Round":
        if self.round_type == RoundType.THEORY and self.previous_round_id is not None:
            raise ValueError("a theory round must not have a previous_round_id")
        if self.round_type != RoundType.THEORY and not self.previous_round_id:
            raise ValueError(f"a {self.round_type.value} round needs a previous_round_id")
        return self

    def with_status(self, new_status: RoundStatus) -> "Round":
        if new_status not in _ALLOWED_TRANSITIONS[self.status]:
            raise ValueError(f"cannot change status from {self.status.value} to {new_status.value}")
        return self.model_copy(update={"status": new_status})

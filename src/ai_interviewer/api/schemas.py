from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from ai_interviewer.config import settings
from ai_interviewer.enums import Level


class InterviewIn(BaseModel):
    description: str = Field(
        min_length=1,
        max_length=settings.MAX_JD_CHARS,
    )
    must_haves: list[str] = Field(
        default_factory=list,
        max_length=20,
    )
    level: Level | None = None


class ConfirmIn(BaseModel):
    level: Level


class AnswerIn(BaseModel):
    text: str = Field(max_length=settings.MAX_ANSWER_CHARS)
    question_index: int | None = Field(default=None, ge=0)


class StepOut(BaseModel):
    kind: Literal["intro", "question", "failed", "finished"]
    message: str | None = None
    index: int | None = None
    total: int | None = None
    text: str | None = None
    failed_step: str | None = None


class InterviewOut(BaseModel):
    interview_id: str
    status: Literal["needs_confirmation", "ready"]
    level: Level
    level_evidence: list[str]
    topics: list[str]
    round_id: str | None = None
    step: StepOut | None = None


class QuestionResultOut(BaseModel):
    index: int
    topic: str
    difficulty: str
    core: bool
    score: int
    skipped: bool
    summary: str


class NextRoundOut(BaseModel):
    name: str
    unlocked: bool
    reason: str | None = None
    expires_at: datetime | None = None


class UsageOut(BaseModel):
    calls: int
    call_budget: int
    tokens: int
    token_budget: int
    estimated: bool


class ResultOut(BaseModel):
    round_id: str
    weighted_total: float
    threshold: float
    passed: bool
    core_failed: bool
    pros: list[str]
    cons: list[str]
    improvement_areas: list[str]
    questions: list[QuestionResultOut]
    next_round: NextRoundOut
    usage: UsageOut


class VoiceStatusOut(BaseModel):
    available: bool
    voice: str | None = None

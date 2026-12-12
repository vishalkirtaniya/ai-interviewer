"""M8: SQLite persistence and the round ID gate. Plain Python, no LangChain."""

import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path

from ai_interviewer.config import settings
from ai_interviewer.enums import RoundStatus, RoundType
from ai_interviewer.schemas import (
    Evaluation,
    EvaluationDraft,
    JobProfile,
    QuestionBank,
    QuestionBankDraft,
    Round,
    RoundResult,
)
from ai_interviewer.scoring import aggregate

# A passed round unlocks only the round that follows it
_NEXT_TYPE = {RoundType.THEORY: RoundType.TECHNICAL, RoundType.TECHNICAL: RoundType.BEHAVIOURAL}

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS interviews ("
    " interview_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, profile TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS rounds ("
    " round_id TEXT PRIMARY KEY,"
    " interview_id TEXT NOT NULL REFERENCES interviews(interview_id),"
    " round_type TEXT NOT NULL, status TEXT NOT NULL,"
    # UNIQUE means the database itself allows one next round per round ID (NULLs are allowed many times)
    " previous_round_id TEXT UNIQUE REFERENCES rounds(round_id),"
    " record TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS rounds_by_interview ON rounds(interview_id)",
    "CREATE TABLE IF NOT EXISTS question_banks ("
    " round_id TEXT PRIMARY KEY REFERENCES rounds(round_id), record TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS evaluations ("
    " round_id TEXT NOT NULL REFERENCES rounds(round_id), question_index INTEGER NOT NULL,"
    " record TEXT NOT NULL, PRIMARY KEY (round_id, question_index))",
    "CREATE TABLE IF NOT EXISTS results ("
    " round_id TEXT PRIMARY KEY REFERENCES rounds(round_id), record TEXT NOT NULL)",
)


class NotFoundError(LookupError):
    pass


class RoundNotOpenError(RuntimeError):  # completing a round that is not in progress
    pass


class RefusalReason(str, Enum):
    UNKNOWN = "unknown"  # no such round ID
    WRONG_INTERVIEW = "wrong_interview"  # the ID belongs to another interview
    WRONG_ROUND_TYPE = "wrong_round_type"  # for example theory -> behavioural
    NOT_COMPLETED = "not_completed"
    NOT_PASSED = "not_passed"  # below the threshold, or a core question scored zero
    EXPIRED = "expired"
    ALREADY_USED = "already_used"


class RoundIdRefused(Exception):
    def __init__(self, reason: RefusalReason):
        super().__init__(reason.value)
        self.reason = reason


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Store:
    def __init__(self, path: Path | str | None = None):
        self._path = str(path or settings.DB_PATH)
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        boot = sqlite3.connect(self._path)
        boot.execute("PRAGMA journal_mode = WAL")  # readers do not block the writer
        boot.close()
        with self._write() as c:
            version = c.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, settings.SCHEMA_VERSION):
                raise RuntimeError(
                    f"database has schema version {version}, this code expects {settings.SCHEMA_VERSION}"
                )
            for statement in _SCHEMA:
                c.execute(statement)
            c.execute(f"PRAGMA user_version = {int(settings.SCHEMA_VERSION)}")

    # connections: one per operation, so server threads never share one
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, timeout=10, isolation_level=None)  # we BEGIN ourselves
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _read(self):
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self):  # all or nothing; IMMEDIATE takes the write lock up front
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    # interviews
    def create_interview(self, profile: JobProfile) -> str:
        interview_id = f"iv_{secrets.token_urlsafe(12)}"
        with self._write() as c:
            c.execute(
                "INSERT INTO interviews VALUES (?, ?, ?)",
                (interview_id, _now().isoformat(), profile.model_dump_json()),
            )
        return interview_id

    def get_profile(self, interview_id: str) -> JobProfile:
        with self._read() as c:
            row = c.execute(
                "SELECT profile FROM interviews WHERE interview_id = ?", (interview_id,)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"unknown interview {interview_id}")
        return JobProfile.model_validate_json(row[0])

    # rounds
    @staticmethod
    def _insert_round(c: sqlite3.Connection, rnd: Round) -> None:
        c.execute(
            "INSERT INTO rounds (round_id, interview_id, round_type, status, previous_round_id, record)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                rnd.round_id,
                rnd.interview_id,
                rnd.round_type.value,
                rnd.status.value,
                rnd.previous_round_id,
                rnd.model_dump_json(),
            ),
        )

    def start_theory_round(
        self, interview_id: str, draft: QuestionBankDraft
    ) -> tuple[Round, QuestionBank]:
        """A first attempt or a retake: always a new round ID and a new question bank."""
        rnd = Round(interview_id=interview_id, round_type=RoundType.THEORY)
        bank = QuestionBank.from_draft(draft, rnd.round_id)
        with self._write() as c:
            if not c.execute(
                "SELECT 1 FROM interviews WHERE interview_id = ?", (interview_id,)
            ).fetchone():
                raise NotFoundError(f"unknown interview {interview_id}")
            self._insert_round(c, rnd)
            c.execute(
                "INSERT INTO question_banks VALUES (?, ?)", (rnd.round_id, bank.model_dump_json())
            )
        return rnd, bank

    def get_round(self, round_id: str) -> Round:
        with self._read() as c:
            row = c.execute("SELECT record FROM rounds WHERE round_id = ?", (round_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"unknown round {round_id}")
        return Round.model_validate_json(row[0])

    def get_bank(self, round_id: str) -> QuestionBank:
        with self._read() as c:
            row = c.execute(
                "SELECT record FROM question_banks WHERE round_id = ?", (round_id,)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"no question bank for round {round_id}")
        return QuestionBank.model_validate_json(row[0])

    def get_result(self, round_id: str) -> RoundResult | None:
        with self._read() as c:
            row = c.execute("SELECT record FROM results WHERE round_id = ?", (round_id,)).fetchone()
        return RoundResult.model_validate_json(row[0]) if row else None

    def get_evaluations(self, round_id: str) -> list[Evaluation]:
        with self._read() as c:
            rows = c.execute(
                "SELECT record FROM evaluations WHERE round_id = ? ORDER BY question_index",
                (round_id,),
            ).fetchall()
        return [Evaluation.model_validate_json(r[0]) for r in rows]

    def complete_round(self, round_id: str, state: dict, judge_model: str) -> RoundResult:
        """Save the answers, scores and result of a finished graph, and close the round.

        The questions come from the saved bank, and the total is recomputed here, so a
        wrong or forged state cannot change who passes.
        """
        if not state.get("done") or not state.get("result") or state.get("round_id") != round_id:
            raise ValueError("the state is not the finished state of this round")
        result = RoundResult.model_validate(state["result"])
        if result.round_id != round_id or result.threshold != settings.PASS_THRESHOLD:
            raise ValueError("the result does not belong to this round or uses another threshold")

        bank = self.get_bank(round_id)
        questions = [{"index": q.index, **q.draft.model_dump(mode="json")} for q in bank.questions]
        card = aggregate(questions, state["evaluations"])
        if (result.weighted_total, result.core_failed) != (card.weighted_total, card.core_failed):
            raise ValueError("the result does not match the scores")

        answers = {a["index"]: a["text"] for a in state["answers"]}
        evaluations = []
        for item in state["evaluations"]:
            draft = EvaluationDraft.model_validate(item["evaluation"])
            draft.check_against(bank.questions[item["index"]].draft)
            evaluations.append(
                Evaluation(
                    round_id=round_id,
                    question_index=item["index"],
                    answer_text=answers.get(item["index"], ""),
                    judge_model=judge_model,
                    evaluation=draft,
                )
            )

        with self._write() as c:
            row = c.execute("SELECT record FROM rounds WHERE round_id = ?", (round_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"unknown round {round_id}")
            rnd = Round.model_validate_json(row[0])
            if rnd.status != RoundStatus.IN_PROGRESS:
                raise RoundNotOpenError(f"round {round_id} is already {rnd.status.value}")
            for ev in evaluations:
                c.execute(
                    "INSERT INTO evaluations VALUES (?, ?, ?)",
                    (round_id, ev.question_index, ev.model_dump_json()),
                )
            c.execute("INSERT INTO results VALUES (?, ?)", (round_id, result.model_dump_json()))
            done = rnd.with_status(RoundStatus.COMPLETED)
            c.execute(
                "UPDATE rounds SET status = ?, record = ? WHERE round_id = ?",
                (done.status.value, done.model_dump_json(), round_id),
            )
        return result

    # the round ID gate
    @staticmethod
    def _check(
        c: sqlite3.Connection,
        interview_id: str,
        round_id: str,
        next_type: RoundType,
        now: datetime,
    ) -> None:
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        row = c.execute(
            "SELECT interview_id, round_type, status FROM rounds WHERE round_id = ?", (round_id,)
        ).fetchone()
        if row is None:
            raise RoundIdRefused(RefusalReason.UNKNOWN)
        owner, round_type, status = row
        if owner != interview_id:
            raise RoundIdRefused(RefusalReason.WRONG_INTERVIEW)
        if _NEXT_TYPE.get(RoundType(round_type)) != next_type:
            raise RoundIdRefused(RefusalReason.WRONG_ROUND_TYPE)
        if status != RoundStatus.COMPLETED.value:
            raise RoundIdRefused(RefusalReason.NOT_COMPLETED)
        saved = c.execute("SELECT record FROM results WHERE round_id = ?", (round_id,)).fetchone()
        if saved is None:
            raise RoundIdRefused(RefusalReason.NOT_COMPLETED)
        result = RoundResult.model_validate_json(saved[0])
        if not result.passed:  # the 80% gate and the core rule
            raise RoundIdRefused(RefusalReason.NOT_PASSED)
        if now >= result.created_at + timedelta(days=settings.ROUND_ID_TTL_DAYS):
            raise RoundIdRefused(RefusalReason.EXPIRED)
        if c.execute("SELECT 1 FROM rounds WHERE previous_round_id = ?", (round_id,)).fetchone():
            raise RoundIdRefused(RefusalReason.ALREADY_USED)

    def check_round_id(
        self,
        interview_id: str,
        round_id: str,
        next_type: RoundType = RoundType.TECHNICAL,
        now: datetime | None = None,
    ) -> None:
        """Read-only: raises RoundIdRefused unless this ID could unlock next_type right now."""
        with self._read() as c:
            self._check(c, interview_id, round_id, next_type, now or _now())

    def unlock_next_round(
        self,
        interview_id: str,
        previous_round_id: str,
        next_type: RoundType = RoundType.TECHNICAL,
        now: datetime | None = None,
    ) -> Round:
        """Check the ID and spend it on a new round, in one transaction."""
        nxt = Round(
            interview_id=interview_id, round_type=next_type, previous_round_id=previous_round_id
        )
        with self._write() as c:
            self._check(c, interview_id, previous_round_id, next_type, now or _now())
            try:
                self._insert_round(c, nxt)
            except sqlite3.IntegrityError:  # the UNIQUE backstop
                raise RoundIdRefused(RefusalReason.ALREADY_USED) from None
        return nxt

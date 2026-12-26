"""M8: SQLite persistence and the round ID gate. Plain Python, no LangChain."""

import json
import secrets
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from dataclasses import dataclass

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
    # M10: one row per LLM call. scope is a round ID; no foreign key, so calls made before the
    # round exists, or by a failed attempt, are still recorded
    "CREATE TABLE IF NOT EXISTS llm_calls ("
    " call_id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT NOT NULL, role TEXT NOT NULL,"
    " model TEXT NOT NULL, started_at TEXT NOT NULL,"
    " status TEXT NOT NULL,"  # started, ok or error
    " prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL,"
    " total_tokens INTEGER NOT NULL,"
    " estimated INTEGER NOT NULL,"  # 1 when the provider sent no token counts
    " latency_ms INTEGER)",
    "CREATE INDEX IF NOT EXISTS llm_calls_by_scope ON llm_calls(scope)",
    # M9: the saved reply to an answer, so a repeated request gets the same reply and no second scoring
    "CREATE TABLE IF NOT EXISTS idempotency ("
    " round_id TEXT NOT NULL, key TEXT NOT NULL, request_hash TEXT NOT NULL,"
    " response TEXT NOT NULL, PRIMARY KEY (round_id, key))",
    # evals: scope is a round or interview ID; re-running a step replaces its record
    "CREATE TABLE IF NOT EXISTS eval_records ("
    " scope TEXT NOT NULL, stage TEXT NOT NULL, subject TEXT NOT NULL, created_at TEXT NOT NULL,"
    " record TEXT NOT NULL, PRIMARY KEY (scope, stage, subject))",
    # accounts
    "CREATE TABLE IF NOT EXISTS users ("
    " user_id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL,"
    " is_admin INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS sessions ("
    " token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(user_id),"
    " expires_at TEXT NOT NULL)",
    # which user an interview or round belongs to
    "CREATE TABLE IF NOT EXISTS owners (item_id TEXT PRIMARY KEY, user_id TEXT NOT NULL)",
    # your own questions, and uploads waiting for review
    "CREATE TABLE IF NOT EXISTS bank_questions (question_id TEXT PRIMARY KEY, record TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS bank_uploads ("
    " upload_id TEXT PRIMARY KEY, status TEXT NOT NULL, created_at TEXT NOT NULL, record TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS eval_runs ("
    " run_id TEXT PRIMARY KEY, suites TEXT NOT NULL, mode TEXT NOT NULL, status TEXT NOT NULL,"
    " created_at TEXT NOT NULL, report TEXT)",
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


class BudgetExceededError(RuntimeError):
    def __init__(self, scope: str, kind: str, used: int, limit: int):
        super().__init__(f"{scope}: {kind} budget reached ({used} of {limit} used)")
        self.scope, self.kind, self.used, self.limit = scope, kind, used, limit


@dataclass(frozen=True)
class RoleUsage:
    role: str
    calls: int
    errors: int
    prompt_tokens: int
    completion_tokens: int
    avg_latency_ms: int


@dataclass(frozen=True)
class Usage:
    scope: str
    calls: int
    errors: int
    total_tokens: int
    estimated_calls: int
    by_role: tuple[RoleUsage, ...]


def new_round_id() -> str:
    return f"rnd_{secrets.token_urlsafe(12)}"


class RoundIdRefused(Exception):
    def __init__(self, reason: RefusalReason):
        super().__init__(reason.value)
        self.reason = reason


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _run(row) -> dict:
    keys = ("run_id", "suites", "mode", "status", "created_at")
    return {**dict(zip(keys, row)), "report": json.loads(row[5]) if row[5] else None}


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

    def update_profile(self, interview_id: str, profile: JobProfile) -> None:
        """
        Replace the saved profile, for example after the user confirms the level.
        """
        with self._write() as c:
            cur = c.execute(
                "UPDATE interviews SET profile = ? WHERE interview_id = ?",
                (profile.model_dump_json(), interview_id),
            )
            if cur.rowcount == 0:
                raise NotFoundError(f"unknown interview {interview_id}")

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
        self, interview_id: str, draft: QuestionBankDraft, round_id: str | None = None
    ) -> tuple[Round, QuestionBank]:
        """A first attempt or a retake: always a new round ID and a new question bank."""
        rnd = Round(
            interview_id=interview_id,
            round_type=RoundType.THEORY,
            **({"round_id": round_id} if round_id else {}),
        )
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

    def begin_call(
        self,
        scope: str,
        role: str,
        model: str,
        prompt_tokens: int,
        max_calls: int | None,
        max_tokens: int | None,
    ) -> int:
        """
        Checks the budget and record the call as started, atomically.
        """
        with self._write() as c:
            calls, tokens = c.execute(
                "SELECT COUNT(*), COALESCE(SUM(total_tokens), 0) FROM llm_calls WHERE scope = ?",
                (scope,),
            ).fetchone()
            if max_calls is not None and calls >= max_calls:
                raise BudgetExceededError(scope, "call", calls, max_calls)
            if max_tokens is not None and tokens >= max_tokens:
                raise BudgetExceededError(scope, "token", tokens, max_tokens)
            cur = c.execute(
                "INSERT INTO llm_calls (scope, role, model, started_at, status, prompt_tokens,"
                " completion_tokens, total_tokens, estimated) VALUES (?, ?, ?, ?, 'started', ?, 0, ?, 1)",
                (scope, role, model, _now().isoformat(), prompt_tokens, prompt_tokens),
            )
            return cur.lastrowid

    def end_call(
        self,
        call_id: int,
        ok: bool,
        latency_ms: int,
        prompt_tokens: int,
        completion_tokens: int,
        estimated: bool,
    ) -> None:
        with self._write() as c:
            c.execute(
                "UPDATE llm_calls SET status = ?, latency_ms = ?, prompt_tokens = ?,"
                " completion_tokens = ?, total_tokens = ?, estimated = ? WHERE call_id = ?",
                (
                    "ok" if ok else "error",
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    prompt_tokens + completion_tokens,
                    int(estimated),
                    call_id,
                ),
            )

    def usage(self, scope: str) -> Usage:
        with self._read() as c:
            rows = c.execute(
                "SELECT role, COUNT(*), SUM(status = 'error'), SUM(prompt_tokens),"
                " SUM(completion_tokens), COALESCE(AVG(latency_ms), 0), SUM(estimated)"
                " FROM llm_calls WHERE scope = ? GROUP BY role ORDER BY role",
                (scope,),
            ).fetchall()
        by_role = tuple(RoleUsage(r[0], r[1], r[2], r[3], r[4], round(r[5])) for r in rows)
        return Usage(
            scope=scope,
            calls=sum(r.calls for r in by_role),
            errors=sum(r.errors for r in by_role),
            total_tokens=sum(r.prompt_tokens + r.completion_tokens for r in by_role),
            estimated_calls=sum(r[6] for r in rows),
            by_role=by_role,
        )

    # accounts
    def create_user(self, email: str, password_hash: str) -> str | None:
        """The new user's ID, or None if the email is taken."""
        user_id = f"usr_{secrets.token_urlsafe(12)}"
        try:
            with self._write() as c:
                c.execute(
                    "INSERT INTO users VALUES (?, ?, ?, 0, ?)",
                    (user_id, email, password_hash, _now().isoformat()),
                )
        except sqlite3.IntegrityError:
            return None
        return user_id

    def login_record(self, email: str) -> tuple[str, str] | None:
        with self._read() as c:
            return c.execute(
                "SELECT user_id, password_hash FROM users WHERE email = ?", (email,)
            ).fetchone()

    def make_admin(self, email: str) -> bool:
        with self._write() as c:
            return c.execute("UPDATE users SET is_admin = 1 WHERE email = ?", (email,)).rowcount > 0

    def add_session(self, token_hash: str, user_id: str, expires_at: datetime) -> None:
        with self._write() as c:
            c.execute("DELETE FROM sessions WHERE expires_at <= ?", (_now().isoformat(),))
            c.execute(
                "INSERT INTO sessions VALUES (?, ?, ?)",
                (token_hash, user_id, expires_at.isoformat()),
            )

    def session_user(self, token_hash: str) -> tuple[str, str, int] | None:
        with self._read() as c:
            return c.execute(
                "SELECT u.user_id, u.email, u.is_admin FROM sessions s JOIN users u USING (user_id)"
                " WHERE s.token_hash = ? AND s.expires_at > ?",
                (token_hash, _now().isoformat()),
            ).fetchone()

    def delete_session(self, token_hash: str) -> None:
        with self._write() as c:
            c.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    def set_owner(self, item_id: str, user_id: str) -> None:
        with self._write() as c:
            c.execute("INSERT OR IGNORE INTO owners VALUES (?, ?)", (item_id, user_id))

    def owns(self, user_id: str, item_id: str) -> bool:
        with self._read() as c:
            return bool(
                c.execute(
                    "SELECT 1 FROM owners WHERE item_id = ? AND user_id = ?", (item_id, user_id)
                ).fetchone()
            )

    # question bank
    def bank_questions(self) -> list[dict]:
        with self._read() as c:
            rows = c.execute("SELECT record FROM bank_questions ORDER BY question_id").fetchall()
        return [json.loads(r[0]) for r in rows]

    def save_upload(self, upload_id: str, items: list[dict], status: str) -> None:
        with self._write() as c:
            c.execute(
                "INSERT INTO bank_uploads VALUES (?, ?, ?, ?) ON CONFLICT(upload_id)"
                " DO UPDATE SET status = excluded.status, record = excluded.record",
                (upload_id, status, _now().isoformat(), json.dumps(items)),
            )

    def get_upload(self, upload_id: str) -> dict | None:
        with self._read() as c:
            row = c.execute(
                "SELECT status, record FROM bank_uploads WHERE upload_id = ?", (upload_id,)
            ).fetchone()
        return {"upload_id": upload_id, "status": row[0], "items": json.loads(row[1])} if row else None

    def pending_upload(self) -> str | None:
        with self._read() as c:
            row = c.execute(
                "SELECT upload_id FROM bank_uploads WHERE status != 'published'"
                " ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
        return row[0] if row else None

    def publish_questions(self, items: list[dict], upload_id: str) -> None:
        with self._write() as c:  # all or nothing
            for q in items:
                c.execute(
                    "INSERT OR REPLACE INTO bank_questions VALUES (?, ?)", (q["id"], json.dumps(q))
                )
            c.execute("UPDATE bank_uploads SET status = 'published' WHERE upload_id = ?", (upload_id,))

    def seen_questions(self, user_id: str) -> Counter:
        """How often each of your questions was already put to this user."""
        with self._read() as c:
            rows = c.execute(
                "SELECT record FROM question_banks JOIN owners o ON o.item_id ="
                " (SELECT interview_id FROM rounds r WHERE r.round_id = question_banks.round_id)"
                " WHERE o.user_id = ?",
                (user_id,),
            ).fetchall()
        return Counter(
            source[5:]
            for (record,) in rows
            for q in json.loads(record)["questions"]
            for source in q["draft"]["source_chunk_ids"]
            if source.startswith("bank:")
        )

    # evals
    def save_evals(self, scope: str, records: list[dict]) -> None:
        with self._write() as c:
            for r in records:
                c.execute(
                    "INSERT OR REPLACE INTO eval_records VALUES (?, ?, ?, ?, ?)",
                    (scope, r["stage"], r["subject"], _now().isoformat(), json.dumps(r)),
                )

    def get_evals(self, scope: str) -> list[dict]:
        with self._read() as c:
            rows = c.execute(
                "SELECT record, created_at FROM eval_records WHERE scope = ? ORDER BY rowid", (scope,)
            ).fetchall()
        return [{**json.loads(r), "created_at": at} for r, at in rows]

    def eval_scopes(self, user_id: str, limit: int = 50) -> list[tuple[str, str]]:
        """(round ID, last activity), newest first. Interview IDs are never listed."""
        with self._read() as c:
            return c.execute(
                "SELECT scope, MAX(created_at) AS at FROM eval_records"
                " JOIN owners ON owners.item_id = scope"
                " WHERE scope LIKE 'rnd%' AND user_id = ? GROUP BY scope ORDER BY at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()

    def create_eval_run(self, run_id: str, suites: str, mode: str) -> None:
        with self._write() as c:
            c.execute(
                "INSERT INTO eval_runs VALUES (?, ?, ?, 'running', ?, NULL)",
                (run_id, suites, mode, _now().isoformat()),
            )

    def finish_eval_run(self, run_id: str, status: str, report: dict) -> None:
        with self._write() as c:
            c.execute(
                "UPDATE eval_runs SET status = ?, report = ? WHERE run_id = ?",
                (status, json.dumps(report), run_id),
            )

    def get_eval_run(self, run_id: str) -> dict | None:
        with self._read() as c:
            row = c.execute("SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)).fetchone()
        return _run(row) if row else None

    def eval_runs(self, limit: int = 30) -> list[dict]:
        with self._read() as c:
            rows = c.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_run(r) for r in rows]

    def get_idempotent(self, round_id: str, key: str) -> tuple[str, str] | None:
        """
        The (request hash, saved response JSON) for this key, if it was used before.
        """
        with self._read() as c:
            return c.execute(
                "SELECT request_hash, response FROM idempotency WHERE round_id = ? AND key = ?",
                (round_id, key),
            ).fetchone()

    def save_idempotent(self, round_id: str, key: str, request_hash: str, response: str) -> None:
        with self._write() as c:
            c.execute(
                "INSERT OR IGNORE INTO idempotency VALUES (?, ?, ?, ?)",
                (round_id, key, request_hash, response),
            )

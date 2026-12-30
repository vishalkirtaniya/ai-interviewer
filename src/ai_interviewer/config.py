import os  # reads environment variables
from dataclasses import (
    dataclass,
    field,
)  # dataclass gives a frozen, typed settings object
from pathlib import Path  # builds file paths in an OS-independent way
from types import MappingProxyType  # read-only view of a dict
from typing import Mapping  # type hint for the read-only weights mapping
from ai_interviewer.enums import Level
from dotenv import load_dotenv  # loads variables from a local .env file

from ai_interviewer.enums import (
    Difficulty,
)  # enum keys avoid string typos in the weights

load_dotenv()  # load .env before any setting below reads the environment

BASE_DIR = (
    Path(__file__).resolve().parent.parent.parent
)  # repo root: two levels up from app/config.py


def _default_mix() -> Mapping[Level, Mapping[Difficulty, int]]:
    E, M, H = Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD
    return MappingProxyType(
        {
            Level.JUNIOR: MappingProxyType({E: 5, M: 4, H: 1}),
            Level.MID: MappingProxyType({E: 2, M: 5, H: 3}),
            Level.SENIOR: MappingProxyType({E: 1, M: 4, H: 5}),
        }
    )


def _default_weights() -> Mapping[Difficulty, int]:  # factory so each Settings gets its own mapping
    return MappingProxyType(  # wrap the dict so nobody can edit it at runtime
        {
            Difficulty.EASY: 1,
            Difficulty.MEDIUM: 2,
            Difficulty.HARD: 3,
        }  # harder questions count more
    )


@dataclass(frozen=True)  # frozen means attributes cannot be reassigned after creation
class Settings:  # all project settings in one place
    # --- interview rules ---
    QUESTION_COUNT: int = 10  # questions generated per round
    MIN_RUBRIC_POINTS_PER_QUESTION: int = 3  # fewest key points a rubric may have
    MAX_RUBRIC_POINTS_PER_QUESTION: int = 5  # most key points a rubric may have
    MIN_SCORE_SCALE: int = 0  # lowest score an evaluator can give
    MAX_SCORE_SCALE: int = 5  # highest score an evaluator can give
    PASS_THRESHOLD: float = 0.8  # weighted total needed to pass (0.8 means 80 percent)
    HIGH_LEVEL_CONFIDENCE: float = 0.7  # at or above this, level detection counts as confident
    DIFFICULTY_WEIGHTS: Mapping[Difficulty, int] = field(
        default_factory=_default_weights
    )  # weight per difficultyi

    # --- text length limits (keep model output short) ---
    MAX_QUESTION_CHARS: int = 400  # longest allowed question text
    MAX_EVIDENCE_CHARS: int = 300  # longest allowed evidence quote
    MAX_SUMMARY_CHARS: int = 200  # longest allowed one-line summary
    MAX_ANSWER_CHARS: int = 6000  # longest candidate answer we accpet
    MAX_FEEDBACK_ITEMS: int = 6  # most pros, cons, or improvement areas

    # --- storage ---
    SCHEMA_VERSION: int = 1  # bump when a stored record's shape changes
    DATA_DIR: Path = BASE_DIR / "data"  # folder for the index and database
    INDEX_DIR: Path = BASE_DIR / "data" / "index"  # where the vector and BM25 index are saved
    DB_PATH: Path = BASE_DIR / "data" / "interviewer.db"  # SQLite file for interviews and rounds

    # --- LLM access (read from the environment) ---
    OPENROUTER_API_KEY: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "")
    )  # secret key, never committed
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    DEFAULT_MODEL: str = field(
        default_factory=lambda: os.getenv("DEFAULT_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    )  # fallback model id
    EMBEDDING_URL: str = "https://openrouter.ai/api/v1/embeddings"
    EMBEDDING_MODEL: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "nomic-ai/nomic-embed-text-v1.5-Q")
    )
    EMBEDDING_DIM: int = 768  # vector size, confirmed by the smoke test
    EMBED_BATCH_SIZE: int = 32  # texts per embedding request
    EMBED_MAX_RETRIES: int = 4  # extra attempts after a temporary failure
    COLLECTION_NAME: str = (
        "course_chunks"  # Chroma collection name (needs at least 3 characters)__init__
    )

    CORS_ORIGINS: str = field(
        default_factory=lambda: os.getenv(
            "CORS_ORIGINS", "https://interview.vishalkirtaniya.in,http://localhost:3000"
        )
    )

    APP_URL: str = field(
        default_factory=lambda: os.getenv("APP_URL", "http://localhost:8000")
    )  # sent to OpenRouter as the referer
    APP_NAME: str = field(
        default_factory=lambda: os.getenv("APP_NAME", "AI-Interviewer")
    )  # sent to OpenRouter as the app title
    MIN_CHUNK_TOKENS: int = 80  # chunks smaller than this get merged into a neighbour
    MAX_CHUNK_TOKENS: int = 800  # chunks larger than this get split
    CHARS_PER_TOKEN: int = 4  # rough size estimate, avoids needing a tokenizer
    MANIFEST_PATH: Path = (
        BASE_DIR / "data" / "manifest.csv"
    )  # the lesson list exported from your spreadsheet
    CHUNKS_PATH: Path = (
        BASE_DIR / "data" / "chunks.jsonl"
    )  # cleaned chunks saved for BM25 and rebuilds

    MIN_SIMILARITY: float = 0.63
    MIN_CANDIDATE_SIMILARITY: float = 0.55
    RRF_K: int = 60
    CANDIDATES_PER_QUERY: int = 20
    CHUNKS_PER_TOPIC: int = 4
    MAX_CHUNKS_PER_LESSON: int = 4
    EVIDENCE_LIMIT: int = 16
    MIN_EVIDENCE_CHUNKS: int = 6

    # M3 job profiler
    CHAT_TIMEOUT_SECONDS: int = 90
    PARSE_RETRIES: int = 2
    MAX_JD_CHARS: int = 8000
    JUNIOR_MAX_YEARS: int = 2
    MID_MAX_YEARS: int = 5

    # M5 question generator and verifier
    DIFFICULTY_MIX: Mapping[Level, Mapping[Difficulty, int]] = field(default_factory=_default_mix)
    MIN_CORE_QUESTIONS: int = 2
    MAX_CORE_QUESTIONS: int = 6
    MAX_MIX_DEVIATION: int = 3
    EVIDENCE_CHARS_PER_CHUNK: int = 1000
    QUESTION_TEMPERATURE: float = 0.4
    DUPLICATE_SIMILARITY: float = 0.7
    MAX_QUESTIONS_PER_CHUNK: int = 3

    FOLLOWUPS_ENABLED: bool = False  # follow-up questions are not built yet, keep this off
    CHECKPOINT_PATH: Path = (
        BASE_DIR / "data" / "checkpoints.db"
    )  # where interview progress is saved

    # M6 evaluation
    MIN_QUOTE_WORDS: int = 3  # shortest quote that can prove a rubric point
    CORE_ZERO_FAILS: bool = True  # a zero on a core question fails the round

    # --- M8 round IDs ---
    ROUND_ID_TTL_DAYS: int = 7

    # M10 call budget (per round: question generation, every answer's evaluation, and feedback')
    ROUND_CALL_BUDGET: int = 25
    ROUND_TOKEN_BUDGET: int = 125_000

    # --- your own questions: how close a job topic must be to count (cosine similarity) ---
    BANK_MIN_SIMILARITY: float = 0.63

    # --- accounts; set SIGNUPS_ENABLED=0 once everyone who needs an account has one ---
    SIGNUPS_ENABLED: bool = field(default_factory=lambda: os.getenv("SIGNUPS_ENABLED", "1") != "0")
    SESSION_TTL_DAYS: int = 7

    # --- eval dashboard (/evals); set EVALS_ENABLED=0 to switch it off ---
    EVALS_ENABLED: bool = field(default_factory=lambda: os.getenv("EVALS_ENABLED", "1") != "0")

    # --- M11 voice (Kokoro text to speech, runs on this machine) ---
    TTS_ENABLED: bool = field(default_factory=lambda: os.getenv("TTS_ENABLED", "1") != "0")
    TTS_DIR: Path = BASE_DIR / "data" / "tts"  # the model files are downloaded here
    TTS_CACHE_DIR: Path = BASE_DIR / "data" / "tts_cache"  # spoken questions, safe to delete
    TTS_MODEL_FILE: str = field(
        default_factory=lambda: os.getenv("TTS_MODEL_FILE", "kokoro-v1.0.int8.onnx")
    )  # int8 is the smallest and fastest on a CPU; kokoro-v1.0.onnx is the full-size one
    TTS_VOICES_FILE: str = "voices-v1.0.bin"
    TTS_VOICE: str = field(default_factory=lambda: os.getenv("TTS_VOICE", "af_heart"))
    TTS_SPEED: float = 1.0  # 1.0 is normal speed
    TTS_MAX_CHARS: int = 800  # longest text one request may speak

    def __post_init__(
        self,
    ) -> None:  # runs right after creation, so bad settings fail at startup
        if self.MIN_RUBRIC_POINTS_PER_QUESTION < 1:  # a rubric needs at least one point
            raise ValueError(
                "MIN_RUBRIC_POINTS_PER_QUESTION must be at least 1"
            )  # clear startup error
        if (
            self.MIN_RUBRIC_POINTS_PER_QUESTION > self.MAX_RUBRIC_POINTS_PER_QUESTION
        ):  # min must not exceed max
            raise ValueError(
                "MIN_RUBRIC_POINTS_PER_QUESTION must not exceed MAX_RUBRIC_POINTS_PER_QUESTION"
            )  # clear error
        if self.MIN_SCORE_SCALE >= self.MAX_SCORE_SCALE:  # the scale needs a range
            raise ValueError("MIN_SCORE_SCALE must be below MAX_SCORE_SCALE")  # clear error
        if not 0 < self.PASS_THRESHOLD <= 1:  # threshold is a fraction above zero
            raise ValueError("PASS_THRESHOLD must be above 0 and at most 1")  # clear error
        if not 0 <= self.HIGH_LEVEL_CONFIDENCE <= 1:  # confidence is a fraction
            raise ValueError("HIGH_LEVEL_CONFIDENCE must be between 0 and 1")  # clear error
        if self.QUESTION_COUNT < 1:  # a round needs at least one question
            raise ValueError("QUESTION_COUNT must be at least 1")  # clear error
        missing = [
            d for d in Difficulty if d not in self.DIFFICULTY_WEIGHTS
        ]  # difficulties without a weight
        if missing:  # every difficulty must have a weight
            raise ValueError(f"DIFFICULTY_WEIGHTS is missing: {missing}")  # name the missing ones
        if any(
            w <= 0 for w in self.DIFFICULTY_WEIGHTS.values()
        ):  # zero or negative weights break scoring
            raise ValueError("DIFFICULTY_WEIGHTS values must be positive")  # clear error
        if self.EMBEDDING_DIM < 1:  # a vector needs at least one number
            raise ValueError("EMBEDDING_DIM must be at least 1")  # clear startup error
        if self.EMBED_BATCH_SIZE < 1:  # a request needs at least one text
            raise ValueError("EMBED_BATCH_SIZE must be at least 1")  # clear startup error
        if self.EMBED_MAX_RETRIES < 0:  # zero means no retries
            raise ValueError("EMBED_MAX_RETRIES must not be negative")  # clear startup error
        if len(self.COLLECTION_NAME) < 3:  # Chroma rejects shorter names
            raise ValueError(
                "COLLECTION_NAME must have at least 3 characters"
            )  # clear startup error
        if self.CHAT_TIMEOUT_SECONDS < 1 or self.MAX_JD_CHARS < 1:  # both must be positive
            raise ValueError(
                "CHAT_TIMEOUT_SECONDS and MAX_JD_CHARS must be at least 1"
            )  # clear startup error
        if self.PARSE_RETRIES < 0:  # zero means no retries
            raise ValueError("PARSE_RETRIES must not be negative")  # clear startup error
        if not 0 <= self.JUNIOR_MAX_YEARS < self.MID_MAX_YEARS:  # the bands must be ordered
            raise ValueError("need 0 <= JUNIOR_MAX_YEARS < MID_MAX_YEARS")  # clear startup error
        if set(self.DIFFICULTY_MIX) != set(Level):  # every level needs a mix
            raise ValueError(
                "DIFFICULTY_MIX must have an entry for every level"
            )  # clear startup error
        for level, mix in self.DIFFICULTY_MIX.items():  # check each level
            if (
                set(mix) != set(Difficulty) or sum(mix.values()) != self.QUESTION_COUNT
            ):  # all difficulties, adding up to the question count
                raise ValueError(
                    f"DIFFICULTY_MIX for {level.value} must cover every difficulty and add up to QUESTION_COUNT"
                )  # clear startup error
        if (
            not 0 <= self.MIN_CORE_QUESTIONS <= self.MAX_CORE_QUESTIONS <= self.QUESTION_COUNT
        ):  # a sensible range
            raise ValueError(
                "need 0 <= MIN_CORE_QUESTIONS <= MAX_CORE_QUESTIONS <= QUESTION_COUNT"
            )  # clear startup error
        if (
            self.MAX_MIX_DEVIATION < 0
            or self.MAX_QUESTIONS_PER_CHUNK < 1
            or self.EVIDENCE_CHARS_PER_CHUNK < 200
        ):  # basic limits
            raise ValueError(
                "MAX_MIX_DEVIATION, MAX_QUESTIONS_PER_CHUNK and EVIDENCE_CHARS_PER_CHUNK are out of range"
            )  # clear startup error
        if (
            not 0 < self.DUPLICATE_SIMILARITY <= 1 or not 0 <= self.QUESTION_TEMPERATURE <= 2
        ):  # fractions and temperature
            raise ValueError(
                "DUPLICATE_SIMILARITY must be in (0, 1] and QUESTION_TEMPERATURE in [0, 2]"
            )  # clear startup error
        if self.MIN_CHUNK_TOKENS >= self.MAX_CHUNK_TOKENS:  # the size window must have a width
            raise ValueError(
                "MIN_CHUNK_TOKENS must be below MAX_CHUNK_TOKENS"
            )  # clear startup error
        if self.CHARS_PER_TOKEN < 1:  # must be a positive ratio
            raise ValueError("CHARS_PER_TOKEN must be at least 1")  # clear startup error
        if (
            not 0 <= self.MIN_CANDIDATE_SIMILARITY <= self.MIN_SIMILARITY <= 1
        ):  # the two cutoffs must be ordered
            raise ValueError(
                "need 0 <= MIN_CANDIDATE_SIMILARITY <= MIN_SIMILARITY <= 1"
            )  # clear startup error
        if (
            self.RRF_K < 1
            or self.CANDIDATES_PER_QUERY < 1
            or self.CHUNKS_PER_TOPIC < 1
            or self.MAX_CHUNKS_PER_LESSON < 1
        ):  # all counts must be positive
            raise ValueError(
                "RRF_K, CANDIDATES_PER_QUERY, CHUNKS_PER_TOPIC and MAX_CHUNKS_PER_LESSON must be at least 1"
            )  # clear startup error
        if (
            not 1 <= self.MIN_EVIDENCE_CHUNKS <= self.EVIDENCE_LIMIT
        ):  # the minimum cannot exceed the maximum
            raise ValueError(
                "need 1 <= MIN_EVIDENCE_CHUNKS <= EVIDENCE_LIMIT"
            )  # clear startup error
        if self.ROUND_ID_TTL_DAYS < 1:  # an ID must live at least a day
            raise ValueError("ROUND_ID_TTL_DAYS must be at least 1")  # clear error
        if self.ROUND_CALL_BUDGET < 1 or self.ROUND_TOKEN_BUDGET < 1:
            raise ValueError("ROUND_CALL_BUDGET and ROUND_TOKEN_BUDGET must be at least 1")

    def require_api_key(
        self,
    ) -> str:  # call this where the chat model is created, not at import time
        if not self.OPENROUTER_API_KEY:  # key missing or empty
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set; add it to your .env file"
            )  # clear, early error
        return self.OPENROUTER_API_KEY  # hand back the key for the caller to use


settings = Settings()  # one shared settings object for the whole app
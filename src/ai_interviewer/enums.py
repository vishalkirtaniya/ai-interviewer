from enum import Enum  # Enum is the base class for fixed sets of named values


class Level(str, Enum):  # interview level; str base makes it serialise as plain text
    JUNIOR = "junior"  # entry-level interview
    MID = "mid"  # mid-level interview
    SENIOR = "senior"  # senior-level interview


class RoundType(str, Enum):  # which round this is
    THEORY = "theory"  # theoretical round (Phase 1)
    TECHNICAL = "technical"  # technical round (Phase 2)
    BEHAVIOURAL = "behavioural"  # behavioural round (Phase 3)


class RoundStatus(str, Enum):  # lifecycle of a round
    IN_PROGRESS = "in_progress"  # questions are still being answered
    COMPLETED = "completed"  # all questions answered and scored
    ABANDONED = "abandoned"  # candidate left or the round timed out


class Difficulty(str, Enum):  # question difficulty, used for scoring weights
    EASY = "easy"  # basic recall or definition
    MEDIUM = "medium"  # needs understanding and trade-offs
    HARD = "hard"  # needs depth and applied reasoning


class LevelSource(str, Enum):  # who decided the interview level
    RULES = "rules"  # decided by the rule-based layer
    LLM = "llm"  # decided by the LLM fallback
    USER = "user"  # confirmed or overridden by the user

import csv
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ai_interviewer.enums import Level

REQUIRED_COLUMNS = {"lesson_id", "phase", "lesson_no", "level", "path"}


class ManifestEntry(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
    )

    lesson_id: str = Field(min_length=1)
    phase: int = Field(ge=0)
    lesson_no: int = Field(ge=0)
    level: Level
    topics: list[str] = Field(default_factory=list)
    path: Path
    include: bool = True

    @field_validator("level", mode="before")
    @classmethod
    def _lower_level(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("topics", mode="before")
    @classmethod
    def _split_topics(cls, value):
        if isinstance(value, str):
            return [t.strip() for t in value.split(";") if t.strip()]
        return value

    @field_validator("include", mode="before")
    @classmethod
    def _parse_include(cls, value):
        if isinstance(value, str):
            word = value.strip().lower()

            if word in {"yes", "y", "true", "1", ""}:
                return True

            if word in {"no", "n", "false", "0"}:
                return False

            raise ValueError(f"include must be yes or no, got '{value}'")

        return value

    @field_validator("path", mode="before")
    @classmethod
    def _path_not_blank(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError("path must not be blank")
        return value


def load_manifest(csv_path: Path) -> list[ManifestEntry]:
    csv_path = Path(csv_path)
    fields = set(ManifestEntry.model_fields)
    entries: list[ManifestEntry] = []
    problems: list[str] = []
    seen: set[str] = set()

    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)

        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest is missing columns: {sorted(missing)}")

        for row_no, row in enumerate(reader, start=2):
            data = {
                k.strip(): (v or "").strip() for k, v in row.items() if k and k.strip() in fields
            }

            try:
                entry = ManifestEntry(**data)

            except ValidationError as exc:
                detail = "; ".join(
                    f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
                )
                problems.append(f"row {row_no}: {detail}")
                continue

            if entry.lesson_id in seen:
                problems.append(f"row {row_no}: duplicate lesson_id '{entry.lesson_id}'")
                continue

            seen.add(entry.lesson_id)

            path = entry.path if entry.path.is_absolute() else csv_path.parent / entry.path

            entry = entry.model_copy(update={"path": path})

            if not entry.include:
                continue

            if not path.is_file():
                problems.append(f"row {row_no}: file not found: {path}")
                continue

            entries.append(entry)

    if problems:
        raise ValueError("manifest has problems:\n" + "\n".join(problems))

    return entries

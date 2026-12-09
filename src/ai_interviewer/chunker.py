import hashlib
import re

from pydantic import BaseModel, ConfigDict

from ai_interviewer.clean import CleanResult
from ai_interviewer.config import settings
from ai_interviewer.manifest import ManifestEntry


FENCE = "`" * 3  # a code-fence marker, built here so this file stays readable
_FENCE_LINE = re.compile(r"^\s*" + FENCE + r"(.*)$")  # a line that opens or closes a fence
_TAGGED_FENCE = re.compile(
    r"^[ \t]*" + FENCE + r"[ \t]*\w", re.MULTILINE
)  # a fence with a language word on the same line, meaning real code
_H2 = re.compile(r"^##\s+(.+?)\s*$")  # level-2 heading
_H3 = re.compile(r"^###\s+(.+?)\s*$")  # level-3 heading
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")  # where one sentence ends and the next begins
_VOLATILE = re.compile(  # signs that a chunk may go out of date
    r"\b(?:gpt|claude|gemini|llama|qwen|deepseek|mistral|o[34]-mini)\b"  # model family names
    r"|\d+(?:\.\d+)?\s?%"  # percentages
    r"|\d+\s?[KMB]\s+tokens?",  # context sizes such as 400K tokens
    re.IGNORECASE,  # ignore capital letters
)

SECTION_TYPES = {  # lesson section name (lower case) -> chunk type
    "learning objectives": "objectives",  # goes into the lesson card
    "the problem": "problem",  # theory
    "problem": "problem",  # same section, name used by some lessons
    "the concept": "concept",  # theory
    "concept": "concept",  # same section, name used by some lessons
    "key terms": "glossary",  # theory
    "build it": "code",  # technical round later
    "use it": "code",  # technical round later
    "exercises": "exercise",  # technical round later
    "interactive lab": "exercise",  # lab instructions
    "practice lab": "exercise",  # lab instructions
    "verify it": "exercise",  # how to run and check the lesson code
    "shipped artifact": "other",  # describes output files, never retrieved
    "capstone connection": "other",  # pointer to the capstone, never retrieved
}
DEFAULT_SECTION_TYPE = (
    "concept"  # unknown sections are mostly explanations, so treat them as theory
)


def section_type(name: str) -> str:  # looks up the chunk type for a section heading
    return SECTION_TYPES.get(
        name.strip().lower(), DEFAULT_SECTION_TYPE
    )  # unknown names become theory


THEORY_SECTION_TYPES = ("problem", "concept", "glossary")  # what the theory round may use


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    chunk_id: str
    lesson_id: str
    lesson_title: str
    phase: int
    lesson_no: int
    level: str
    topics: list[str]
    section: str
    subsection: str
    section_type: str
    has_code: bool
    volatile: bool
    est_tokens: int
    text: str

    def metadata(self) -> dict[str, str | int | bool]:
        return {
            "chunk_id": self.chunk_id,
            "lesson_id": self.lesson_id,
            "lesson_title": self.lesson_title,
            "phase": self.phase,
            "lesson_no": self.lesson_no,
            "level": self.level,
            "topics": "; ".join(self.topics),
            "section": self.section,
            "subsection": self.subsection,
            "section_type": self.section_type,
            "has_code": self.has_code,
            "volatile": self.volatile,
            "est_tokens": self.est_tokens,
        }


def _tokens(text: str) -> int:
    return max(1, len(text) // settings.CHARS_PER_TOKEN)


def _split_blocks(text: str) -> list[tuple[str, str, str]]:  # (section, subsection, body) in order
    blocks: list[tuple[str, str, str]] = []
    body: list[str] = []
    state = {"h2": "", "h3": ""}
    in_fence = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            blocks.append((state["h2"], state["h3"], content))
        body.clear()

    for line in text.split("\n"):
        if _FENCE_LINE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            m2, m3 = _H2.match(line), _H3.match(line)

            if m2:
                flush()
                state["h2"], state["h3"] = m2.group(1), ""
                continue
            if m3:
                flush()
                state["h3"] = m3.group(1)
                continue
        body.append(line)
    flush()
    return blocks


def _units(text: str) -> list[str]:
    units: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if _FENCE_LINE.match(line):
            in_fence = not in_fence
        current.append(line)
        if not in_fence and line.strip() == "":
            unit = "\n".join(current).strip()
            if unit:
                units.append(unit)
            current = []
    tail = "\n".join(current).strip()
    if tail:
        units.append(tail)
    return units


def _hard_split(unit: str, limit: int) -> list[str]:
    parts: list[str] = []
    current = ""

    def split_line(line: str) -> list[str]:
        pieces: list[str] = []

        while len(line) > limit:
            cut = line.rfind(" ", 0, limit + 1)

            if cut <= 0:
                cut = limit

            pieces.append(line[:cut])
            line = line[cut:].lstrip()

        if line:
            pieces.append(line)

        return pieces

    for line in unit.split("\n"):
        if len(line) > limit:
            if current:
                parts.append(current)
                current = ""

            line_parts = split_line(line)

            parts.extend(line_parts[:-1])
            current = line_parts[-1]
            continue

        if current and len(current) + 1 + len(line) > limit:
            parts.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line

    if current:
        parts.append(current)

    return parts


def _split_large(text: str, max_tokens: int) -> list[str]:
    limit = max_tokens * settings.CHARS_PER_TOKEN

    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    current = ""
    for unit in _units(text):
        pieces = _hard_split(unit, limit) if len(unit) > limit else [unit]
        for piece in pieces:
            if current and len(current) + 2 + len(piece) > limit:
                parts.append(current)
                current = piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current:
        parts.append(current)
    return parts


def _merge_small(items: list[tuple[str, str]]) -> list[tuple[str, str]]:
    low = settings.MIN_CHUNK_TOKENS * settings.CHARS_PER_TOKEN
    merged: list[tuple[str, str]] = []

    def titled(sub: str, body: str) -> str:
        return f"{sub}\n{body}" if sub else body

    for sub, body in items:
        if merged and len(body) < low:
            prev_sub, prev_body = merged[-1]
            merged[-1] = (prev_sub, f"{prev_body}\n\n{titled(sub, body)}")
        else:
            merged.append((sub, body))
    if len(merged) > 1 and len(merged[0][1]) < low:
        (sub0, body0), (sub1, body1) = merged[0], merged[1]
        merged[:2] = [(sub1, f"{titled(sub0, body0)}\n\n{body1}")]
    return merged


def _key_terms(body: str) -> list[str]:
    terms: list[str] = []
    for line in body.split("\n"):
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        first = cells[0] if cells else ""
        if first and not set(first) <= set("-: ") and first.lower() != "term":
            terms.append(first)
    return terms


def _chunk_id(*parts: object) -> str:
    raw = "|".join(str(p) for p in parts)
    return "c_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _make_chunk(
    clean: CleanResult,
    entry: ManifestEntry,
    section: str,
    sub: str,
    stype: str,
    part_no: int,
    body: str,
) -> Chunk:
    header = " > ".join(p for p in (clean.title, section, sub) if p)
    text = f"{header}\n\n{body}"

    return Chunk(
        chunk_id=_chunk_id(entry.lesson_id, section, sub, part_no, body),
        lesson_id=entry.lesson_id,
        lesson_title=clean.title,
        phase=entry.phase,
        lesson_no=entry.lesson_no,
        level=entry.level.value,
        topics=entry.topics,
        section=section,
        subsection=sub,
        section_type=stype,
        has_code=bool(_TAGGED_FENCE.search(body)),
        volatile=bool(_VOLATILE.search(body)),
        est_tokens=_tokens(text),
        text=text,
    )


def _first_paragraph(body: str, max_chars: int = 400) -> str:  # first prose paragraph, kept short
    for unit in _units(body):  # walk the paragraphs
        if _FENCE_LINE.match(unit.split("\n", 1)[0]):  # skip code blocks
            continue  # next paragraph
        if len(unit) <= max_chars:  # short enough
            return unit  # use it whole
        return unit[:max_chars].rsplit(" ", 1)[0] + "..."  # cut at a word boundary
    return ""  # nothing suitable


def _header_tokens(
    title: str, section: str, sub: str
) -> int:  # size of the header line added to each chunk
    header = " > ".join(p for p in (title, section, sub) if p)  # same header as _make_chunk builds
    return -(-(len(header) + 2) // settings.CHARS_PER_TOKEN)  # round up, plus the blank line


def _lesson_card(
    clean: CleanResult, entry: ManifestEntry, objectives: str, blurb: str, terms: list[str]
) -> Chunk:  # one short summary chunk per lesson
    first = (
        _SENTENCE_END.split(clean.tagline, maxsplit=1)[0] if clean.tagline else ""
    )  # first sentence only
    parts = [clean.title]  # always start with the title
    if first:  # add the tagline sentence
        parts.append(first)  # keep it short
    if objectives:  # most lessons have objectives
        parts.append("Learning objectives:\n" + objectives)  # as written
    elif blurb:  # older lessons do not, so use the problem paragraph
        parts.append(blurb)  # a short description instead
    if terms:  # add the key term names
        parts.append("Key terms: " + ", ".join(terms))  # names only
    body = "\n\n".join(parts)  # the card text
    return Chunk(
        chunk_id=_chunk_id(entry.lesson_id, "lesson_card", body),
        lesson_id=entry.lesson_id,
        lesson_title=clean.title,
        phase=entry.phase,
        lesson_no=entry.lesson_no,
        level=entry.level.value,
        topics=entry.topics,
        section="Lesson card",
        subsection="",
        section_type="lesson_card",
        has_code=False,  # cards hold no code
        volatile=bool(_VOLATILE.search(body)),
        est_tokens=_tokens(body),
        text=body,
    )


def build_chunks(
    clean: CleanResult, entry: ManifestEntry
) -> list[Chunk]:  # cleaned lesson in, chunks out (card first)
    objectives = ""  # text of Learning Objectives
    blurb = ""  # first paragraph of The Problem, used when there are no objectives
    terms: list[str] = []  # key term names
    groups: dict[str, list[tuple[str, str]]] = {}  # section -> its subsections, in order

    for section, sub, body in _split_blocks(clean.text):  # walk the lesson blocks
        stype = section_type(section)  # what kind of section
        if stype == "objectives":  # card material, not a chunk of its own
            objectives = body  # remember it
            continue  # next block
        if stype == "glossary":  # also feeds the card
            terms = _key_terms(body)  # remember the names
        if stype == "problem" and not blurb:  # first problem paragraph
            blurb = _first_paragraph(body)  # remember it
        groups.setdefault(section, []).append((sub, body))  # collect under its section

    chunks: list[Chunk] = []  # result
    for section, items in groups.items():  # one section at a time
        stype = section_type(section)  # its chunk type
        for sub, body in _merge_small(items):  # merge tiny subsections
            budget = max(
                1, settings.MAX_CHUNK_TOKENS - _header_tokens(clean.title, section, sub)
            )  # leave room for the header
            for part_no, part in enumerate(_split_large(body, budget)):  # split huge ones
                chunks.append(
                    _make_chunk(clean, entry, section, sub, stype, part_no, part)
                )  # build the chunk
    return [_lesson_card(clean, entry, objectives, blurb, terms)] + chunks  # card first

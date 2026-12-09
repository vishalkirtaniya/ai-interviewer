from ai_interviewer.chunker import (
    FENCE as F,
    THEORY_SECTION_TYPES,
    _split_large,
    build_chunks,
    _hard_split,
)  # code under test
from ai_interviewer.clean import clean_lesson  # real cleaner, so the tests cover the pipeline
from ai_interviewer.config import settings  # size limits
from ai_interviewer.enums import Level  # level enum
from ai_interviewer.manifest import ManifestEntry  # lesson metadata


def entry() -> ManifestEntry:  # a valid manifest entry
    return ManifestEntry(
        lesson_id="p11-01",
        phase=11,
        lesson_no=1,
        level=Level.JUNIOR,
        topics=["prompting"],
        path="x.md",
    )  # path unused here


def filler(words: int) -> str:  # text of a known size
    return "alpha " * words  # 6 characters per word


def lesson(concept_tail: str = "") -> str:  # a small lesson with every section type
    return (  # assembled text
        "# Demo Lesson\n\n> First sentence here. Second sentence here.\n\n**Type:** Build\n\n"
        "## Learning Objectives\n\n- Explain X\n- Build Y\n\n"
        f"## The Problem\n\n{filler(80)}\n\n"
        f"## The Concept\n\n### Alpha\n\n{filler(80)}\n\n### Beta\n\nVolatile claim: GPT-5 has 400K tokens. {filler(80)}\n\n### Tiny\n\nShort.\n{concept_tail}\n"
        f"## Build It\n\n### Step 1\n\n{F}python\nx = 1\n{F}\n\n"
        f"## Key Terms\n\n| Term | Meaning |\n|------|---------|\n| API key | secret |\n| Token | unit |\n\n"
        f"## Exercises\n\n1. Do the thing.\n"
    )


def chunks(text: str | None = None, concept_tail: str = ""):  # clean and chunk the sample
    return build_chunks(
        clean_lesson(text or lesson(concept_tail)), entry()
    )  # concept_tail now reaches the lesson


def test_section_types_and_card_first():  # every section maps to the right type
    cs = chunks()  # build chunks
    assert cs[0].section_type == "lesson_card"  # the card comes first
    assert {c.section_type for c in cs} == {
        "lesson_card",
        "problem",
        "concept",
        "code",
        "glossary",
        "exercise",
    }  # all types, no "objectives"


def test_header_prepended():  # each chunk says where it came from
    alpha = next(c for c in chunks() if c.subsection == "Alpha")  # the Alpha chunk
    assert alpha.text.startswith("Demo Lesson > The Concept > Alpha\n\n")  # header line


def test_tiny_subsection_merged_into_previous():  # small pieces do not stand alone
    concept = [c for c in chunks() if c.section == "The Concept"]  # concept chunks
    assert [c.subsection for c in concept] == ["Alpha", "Beta"]  # Tiny is gone as its own chunk
    assert "Tiny\nShort." in concept[-1].text  # its text and name moved into Beta


def test_heading_inside_code_does_not_split():  # headings in code are not real headings
    cs = chunks(
        concept_tail=f"\n### Code Demo\n\n{filler(80)}\n{F}python\n## fake heading\nprint(1)\n{F}\n"
    )  # fence holds a fake heading
    demo = next(c for c in cs if c.subsection == "Code Demo")  # the chunk with the fence
    assert "## fake heading" in demo.text  # stayed inside the chunk
    assert not any(c.section == "fake heading" for c in cs)  # and made no new section


def test_ids_are_deterministic_and_unique():  # same input, same IDs
    a, b = chunks(), chunks()  # build twice
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]  # identical
    assert len({c.chunk_id for c in a}) == len(a)  # all different from each other


def test_changed_text_changes_id():
    original = lesson()

    edited = original.replace(
        "### Alpha\n\n" + filler(80),
        "### Alpha\n\n" + filler(79) + "gamma ",
        1,
    )

    before = next(c for c in chunks(original) if c.subsection == "Alpha")
    after = next(c for c in chunks(edited) if c.subsection == "Alpha")

    assert before.chunk_id != after.chunk_id


def test_volatile_flag():  # model names and sizes are flagged
    by_sub = {c.subsection: c for c in chunks()}  # lookup by subsection
    assert by_sub["Beta"].volatile is True  # mentions GPT-5 and 400K tokens
    assert by_sub["Alpha"].volatile is False  # plain text


def test_has_code_only_for_tagged_fences():  # untagged fences are prompt text, not code
    cs = chunks(
        concept_tail=f"\n### Prompt Example\n\n{filler(80)}\n{F}\nYou are an expert.\n{F}\n"
    )  # untagged fence
    assert next(c for c in cs if c.subsection == "Step 1").has_code is True  # python fence
    assert next(c for c in cs if c.subsection == "Prompt Example").has_code is False  # plain fence


def test_lesson_card_content():  # the card summarises the lesson
    card = chunks()[0].text  # the card text
    assert "First sentence here." in card and "Second sentence" not in card  # first sentence only
    assert "Explain X" in card and "Key terms: API key, Token" in card  # objectives and key terms


def test_theory_filter_excludes_code_and_exercises():  # the theory round must not see these
    theory = [c for c in chunks() if c.section_type in THEORY_SECTION_TYPES]  # theory chunks
    assert theory and all(
        c.section_type not in {"code", "exercise"} for c in theory
    )  # none leaked in


def test_large_text_is_split_within_limit():  # oversized text becomes several parts
    text = "\n\n".join(filler(250) for _ in range(5))  # 5 paragraphs of 1500 characters
    parts = _split_large(text, max_tokens=300)  # limit 1200 characters
    assert len(parts) >= 3  # split into several parts
    assert all(len(p) <= 300 * settings.CHARS_PER_TOKEN for p in parts)  # each part fits


def test_code_block_stays_whole_when_it_fits():  # no cutting a block in half if it fits
    block = f"{F}python\n" + "x = 1\n\ny = 2\n" * 40 + F  # a block with blank lines inside
    text = f"{filler(150)}\n\n{block}\n\n{filler(150)}"  # prose around it
    parts = _split_large(text, max_tokens=400)  # limit 1600 characters
    assert all(p.count(F) % 2 == 0 for p in parts)  # every part has complete fences


def test_metadata_is_chroma_safe():  # only simple values
    meta = chunks()[1].metadata()  # one chunk's metadata
    assert all(isinstance(v, (str, int, bool)) for v in meta.values())  # no lists or None
    assert meta["topics"] == "prompting" and "text" not in meta  # lists joined, text excluded


def test_section_aliases_and_defaults():  # alternate names and unknown sections get sensible types
    text = (  # a lesson using the odd section names
        "# T\n\n> Tag.\n\n**Type:** Build\n\n## Problem\n\n"
        + filler(60)
        + "\n\n## Concept\n\n"
        + filler(60)
        + "\n\n## Pitfalls\n\n"
        + filler(60)
        + "\n\n## Interactive Lab\n\n"
        + filler(60)
        + "\n\n## Shipped Artifact\n\n"
        + filler(60)
        + "\n"
    )
    types = {c.section: c.section_type for c in chunks(text)[1:]}  # skip the lesson card
    assert types == {  # expected mapping
        "Problem": "problem",
        "Concept": "concept",
        "Pitfalls": "concept",  # unknown names default to theory
        "Interactive Lab": "exercise",
        "Shipped Artifact": "other",
    }


def test_header_counts_toward_size_limit():  # the header must not push a chunk over the limit
    text = (  # a concept section that must be split
        "# T\n\n> Tag.\n\n**Type:** Build\n\n## The Concept\n\n### Long\n\n"
        + "\n\n".join(filler(150) for _ in range(12))
        + "\n"
    )
    cs = [c for c in chunks(text) if c.section_type == "concept"]  # the split chunks
    assert len(cs) >= 2  # it was split
    assert all(c.est_tokens <= settings.MAX_CHUNK_TOKENS for c in cs)  # none over the limit


def test_long_single_line_is_split_within_limit():  # one huge line is cut, nothing lost
    parts = _hard_split("x" * 5000, 1000)  # a line with no spaces
    assert all(len(p) <= 1000 for p in parts)  # each part fits
    assert "".join(parts) == "x" * 5000  # nothing was dropped


def test_card_falls_back_to_problem_blurb():  # lessons without objectives still get a useful card
    text = (  # no Learning Objectives section
        "# T\n\n> Tag. More.\n\n**Type:** Build\n\n## The Problem\n\n"
        "First paragraph about the issue.\n\nSecond paragraph.\n\n## The Concept\n\n"
        + filler(80)
        + "\n"
    )
    card = chunks(text)[0].text  # the card text
    assert "First paragraph about the issue." in card  # blurb used
    assert (
        "Second paragraph" not in card and "Learning objectives" not in card
    )  # only the first paragraph

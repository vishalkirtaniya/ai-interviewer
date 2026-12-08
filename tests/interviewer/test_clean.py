from ai_interviewer.clean import clean_lesson  # the function under test

F = "`" * 3  # a code-fence marker, built here so it doesn't clash with markdown

SAMPLE = f"""# Prompt Engineering

> Most people write prompts like texting.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 10, Lessons 01-05

## The Problem

See the [OpenAI guide](https://example.com/guide) now.
![badge](https://img.shields.io/x.svg)

{F}mermaid
graph TD
  A --> B
{F}

{F}figure
cot-decomposition
{F}

## Build It

{F}python
# a comment, not a title
## not a heading either


x = 1
{F}

| Term | Meaning |
|------|---------|
| API key | a secret |

<!-- hidden note -->Visible text.

## Ship It

This lesson produces files.

## Further Reading

- [Wei et al., 2022](https://arxiv.org/abs/2201.11903) -- CoT paper
"""  # a small lesson that exercises every rule


def test_front_matter_extracted_and_removed():  # title, quote and bold lines move to fields
    r = clean_lesson(SAMPLE)  # clean the sample
    assert r.title == "Prompt Engineering"  # title extracted
    assert r.tagline == "Most people write prompts like texting."  # quote extracted
    assert r.metadata == {
        "type": "Build",
        "languages": "Python",
        "prerequisites": "Phase 10, Lessons 01-05",
    }  # parsed
    assert r.text.startswith("## The Problem")  # body starts at the first section
    assert "**Type:**" not in r.text  # metadata lines are gone from the body


def test_diagrams_and_figures_removed():  # these blocks carry no teachable text
    r = clean_lesson(SAMPLE)  # clean the sample
    assert "graph TD" not in r.text and "cot-decomposition" not in r.text  # content removed
    assert r.report["mermaid_blocks_removed"] == 1  # counted
    assert r.report["figure_blocks_removed"] == 1  # counted


def test_code_block_kept_intact():  # code is never edited
    r = clean_lesson(SAMPLE)  # clean the sample
    assert "# a comment, not a title" in r.text  # # comment inside code is not a title
    assert "## not a heading either" in r.text  # ## inside code is not a heading
    assert "either\n\n\nx = 1" in r.text  # blank lines inside code are preserved
    assert r.report["code_blocks_kept"] == 1  # counted


def test_table_kept():  # tables stay whole
    assert "| API key | a secret |" in clean_lesson(SAMPLE).text  # row survives


def test_links_images_and_comments():  # inline clean-up rules
    r = clean_lesson(SAMPLE)  # clean the sample
    assert "See the OpenAI guide now." in r.text  # link text kept
    assert "example.com" not in r.text and "shields" not in r.text  # URLs and image removed
    assert "hidden note" not in r.text and "Visible text." in r.text  # comment removed, text kept
    assert (
        r.report["links_unwrapped"],
        r.report["images_removed"],
        r.report["html_comments_removed"],
    ) == (1, 1, 1)  # counts


def test_sections_dropped_and_references_kept():  # Ship It and Further Reading leave the text
    r = clean_lesson(SAMPLE)  # clean the sample
    assert "Ship It" not in r.text and "This lesson produces files." not in r.text  # Ship It gone
    assert "Further Reading" not in r.text and "arxiv" not in r.text  # Further Reading gone
    assert r.references == ["Wei et al., 2022"]  # paper title kept
    assert r.report["sections_dropped"] == 2  # counted


def test_heading_inside_code_does_not_drop_a_section():  # headings in code are not real headings
    raw = f"## Build It\n{F}\n## Further Reading\nstill code\n{F}\nafter\n"  # fake heading inside a fence
    r = clean_lesson(raw)  # clean it
    assert "still code" in r.text and "after" in r.text  # nothing was dropped
    assert r.report.get("sections_dropped", 0) == 0  # no section removed


def test_idempotent():  # cleaning twice equals cleaning once
    once = clean_lesson(SAMPLE)  # first pass
    assert clean_lesson(once.text).text == once.text  # second pass changes nothing


def test_crlf_input_same_as_lf():  # Windows line endings give the same result
    assert (
        clean_lesson(SAMPLE.replace("\n", "\r\n")).text == clean_lesson(SAMPLE).text
    )  # identical output


def test_empty_and_blank_input():  # no crash on nothing
    assert clean_lesson("").text == ""  # empty string
    assert clean_lesson("   \n\n").text == ""  # only whitespace


def test_unclosed_fence_is_flagged():  # a broken file is reported, not hidden
    r = clean_lesson(f"## A\n{F}python\nx=1")  # the fence never closes
    assert r.report["unclosed_fence"] == 1  # flagged
    assert "x=1" in r.text  # content kept

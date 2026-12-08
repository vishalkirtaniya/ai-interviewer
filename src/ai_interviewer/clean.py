import re
from collections import Counter
from dataclasses import dataclass

DROP_FENCE_LANGS = {"mermaid", "figure"}
DROP_SECTIONS = {"ship it", "further reading"}
REFERENCE_SECTION = "further reading"
_FENCE = re.compile(r"^\s*`{3}(.*)$")  # a line that opens or closes a code fence (three backticks)
_H1 = re.compile(r"^#\s+(.+?)\s*$")  # a level-1 heading: the lesson title
_H2 = re.compile(r"^##\s+(.+?)\s*$")  # a level-2 heading: a section start
_META = re.compile(r"^\*\*([A-Za-z ]+):\*\*\s*(.*)$")  # a line like **Type:** Build
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")  # markdown image: ![alt](url)
_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")  # markdown link: [text](url), not an image
_HTML_COMMENT = re.compile(r"<!--.*?-->")  # single-line HTML comment


@dataclass(frozen=True)
class CleanResult:
    text: str
    title: str
    tagline: str
    metadata: dict[str, str]
    references: list[str]
    report: dict[str, int]


def _fence_lang(info: str) -> str:
    parts = info.strip().split()
    return parts[0].lower() if parts else ""


def clean_lesson(raw: str) -> CleanResult:
    report: Counter[str] = Counter()
    text = raw.lstrip("\ufeff")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    lines = text.split("\n")

    title = ""
    tagline = ""
    metadata: dict[str, str] = {}
    references: list[str] = []
    kept: list[str] = []

    in_fence = False
    drop_fence = False
    section_dropped = False
    current_h2 = ""
    seen_h2 = False

    for line in lines:
        fence = _FENCE.match(line)
        if fence:
            if not in_fence:
                in_fence = True
                lang = _fence_lang(fence.group(1))
                drop_fence = lang in DROP_FENCE_LANGS
                if drop_fence and not section_dropped:
                    report[f"{lang}_blocks_removed"] += 1
                elif not drop_fence and not section_dropped:
                    key = "code_blocks_kept" if lang else "plain_blocks_kept"
                    report[key] += 1
            else:
                in_fence = False
            if not (drop_fence or section_dropped):
                kept.append(line)
            if not in_fence:
                drop_fence = False
            continue
        if in_fence:
            if not (drop_fence or section_dropped):
                kept.append(line)
            continue
        h2 = _H2.match(line)
        if h2:
            current_h2 = h2.group(1).strip().lower()
            seen_h2 = True
            section_dropped = current_h2 in DROP_SECTIONS
            if section_dropped:
                report["sections_dropped"] += 1
                continue

        if section_dropped:
            if current_h2 == REFERENCE_SECTION:
                for match in _LINK.finditer(line):
                    references.append(match.group(1).strip())
            continue

        if not seen_h2:
            h1 = _H1.match(line)
            if h1 and not title:
                title = h1.group(1).strip()
                continue
            if title and not tagline and line.startswith(">"):
                tagline = line.lstrip("> ").strip()
                continue
            meta = _META.match(line)
            if meta:
                key = meta.group(1).strip().lower().replace(" ", "_")
                metadata[key] = meta.group(2).strip()
                report["metadata_lines_removed"] += 1
                continue

        line, n = _HTML_COMMENT.subn("", line)
        report["html_comments_removed"] += n
        line, n = _IMAGE.subn("", line)  # remove images (badges, figures)
        report["images_removed"] += n  # count them
        line, n = _LINK.subn(r"\1", line)  # keep the link text, drop the URL
        report["links_unwrapped"] += n  # count them
        line = line.rstrip()
        if line == "" and (not kept or kept[-1] == ""):
            continue
        kept.append(line)

    if in_fence:
        report["unclosed_fence"] = 1
    while kept and kept[-1] == "":
        kept.pop()
    body = "\n".join(kept) + "\n" if kept else ""

    report["chars_before"] = len(raw)
    report["chars_after"] = len(body)
    return CleanResult(
        text=body,
        title=title,
        tagline=tagline,
        metadata=metadata,
        references=references,
        report=dict(report),
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    result = clean_lesson(Path(sys.argv[1]).read_text(encoding="utf=8"))
    print(result.text)
    print("---")
    print(f"TITLE: {result.title}")
    print(f"TAGLINE: {result.tagline}")
    print(f"METADATA: {result.metadata}")
    print(f"REFERENCES: {result.references}")
    print(f"REPORT: {result.report}")

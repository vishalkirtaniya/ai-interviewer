import argparse  # command-line options
import re  # patterns for leftover-noise checks
from pathlib import Path  # file paths

from ai_interviewer.clean import clean_lesson  # the cleaner under audit

LEFTOVERS = {  # things that should never survive cleaning: label -> pattern
    "image": re.compile(r"!\[[^\]]*\]\("),  # a markdown image
    "link_url": re.compile(r"\]\(https?://"),  # a link that kept its URL
    "mermaid_fence": re.compile(r"`{3}\s*mermaid"),  # a diagram block
    "figure_fence": re.compile(r"`{3}\s*figure"),  # a figure block
    "meta_line": re.compile(r"^\*\*[A-Za-z ]+:\*\*", re.MULTILINE),  # a bold metadata line
    "dropped_section": re.compile(
        r"^##\s+(ship it|further reading)\s*$", re.IGNORECASE | re.MULTILINE
    ),  # a removed section
    "nbsp": re.compile("\u00a0"),  # a non-breaking space
    "triple_blank": re.compile(r"\n\n\n\n"),  # three blank lines in a row outside code
}


def main() -> None:  # entry point
    parser = argparse.ArgumentParser(
        description="Audit the lesson cleaner on a real corpus"
    )  # describe the tool
    parser.add_argument(
        "corpus", type=Path, help="folder containing the lesson files"
    )  # where the lessons are
    parser.add_argument(
        "--glob", default="**/*.md", help="which files to scan, e.g. '**/README.md'"
    )  # file pattern
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/clean_preview"),
        help="where cleaned copies are written",
    )  # output folder
    args = parser.parse_args()  # read the options

    args.out.mkdir(parents=True, exist_ok=True)  # create the output folder
    files = sorted(args.corpus.glob(args.glob))  # find candidate files
    lessons, skipped, flagged = 0, 0, 0  # counters
    totals: dict[str, int] = {}  # sum of every report counter

    for path in files:  # audit each file
        raw = path.read_text(encoding="utf-8", errors="replace")  # read it
        result = clean_lesson(raw)  # clean it
        if not result.title or "type" not in result.metadata:  # not shaped like a lesson
            skipped += 1  # count it and move on
            continue  # skip non-lessons such as index pages
        lessons += 1  # this is a lesson
        problems: list[str] = []  # issues found in this file

        for key, value in result.report.items():  # add this file's counters to the totals
            totals[key] = totals.get(key, 0) + value  # running sum
        if result.report.get("unclosed_fence"):  # a fence never closed
            problems.append("unclosed code fence")  # flag it
        ratio = result.report["chars_after"] / max(
            result.report["chars_before"], 1
        )  # share of text kept
        if ratio < 0.3:  # removed more than 70 percent
            problems.append(f"kept only {ratio:.0%} of the text")  # suspicious
        if ratio > 0.98:  # barely anything removed
            problems.append("almost nothing removed")  # suspicious
        if len(result.text) < 200:  # nearly empty body
            problems.append("body is very short")  # suspicious
        for label, pattern in LEFTOVERS.items():  # look for leftover noise
            if pattern.search(result.text):  # found some
                problems.append(f"leftover: {label}")  # flag it
        if clean_lesson(result.text).text != result.text:  # cleaning twice should change nothing
            problems.append("not idempotent")  # flag it

        name = "__".join(path.relative_to(args.corpus).parts)  # flat file name from the path
        (args.out / f"{name}.cleaned.md").write_text(
            result.text, encoding="utf-8"
        )  # save the cleaned copy
        if problems:  # report this file
            flagged += 1  # count it
            print(
                f"FLAG  {path.relative_to(args.corpus)}: {'; '.join(problems)}"
            )  # one line per file

    print("-" * 60)  # separator
    print(
        f"scanned {len(files)} files: {lessons} lessons, {skipped} skipped (no title or Type line)"
    )  # overview
    print(f"flagged {flagged} lessons")  # how many need a look
    for key in sorted(totals):  # totals per rule
        print(f"  {key}: {totals[key]}")  # e.g. mermaid_blocks_removed


if __name__ == "__main__":  # run when executed directly
    main()  # start

import sys  # command-line arguments
from collections import Counter  # counts chunk types
from pathlib import Path  # file paths

from ai_interviewer.chunker import build_chunks  # the chunker under review
from ai_interviewer.clean import clean_lesson  # the cleaner
from ai_interviewer.manifest import load_manifest  # the manifest loader


def main() -> None:  # entry point
    entries = load_manifest(Path(sys.argv[1]))  # lessons listed in the CSV
    for entry in entries:  # preview each lesson
        clean = clean_lesson(entry.path.read_text(encoding="utf-8"))  # clean it
        chunks = build_chunks(clean, entry)  # chunk it
        print(
            f"\n=== {entry.lesson_id}: {clean.title} ({len(chunks)} chunks) ==="
        )  # lesson heading
        for c in chunks:  # one line per chunk
            flags = ("V" if c.volatile else "-") + (
                "C" if c.has_code else "-"
            )  # V = volatile, C = has code
            label = (
                f"{c.section} > {c.subsection}" if c.subsection else c.section
            )  # where it came from
            print(
                f"{c.chunk_id}  {c.section_type:<12} {c.est_tokens:>5} tok  {flags}  {label}"
            )  # the summary line
        print("types:", dict(Counter(c.section_type for c in chunks)))  # counts per type


if __name__ == "__main__":  # run when executed directly
    main()  # start

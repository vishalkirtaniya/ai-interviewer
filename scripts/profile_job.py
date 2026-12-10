import argparse  # command-line options
from pathlib import Path  # file paths

from ai_interviewer.profiler import profile_job  # the profiler


def main() -> None:  # entry point
    ap = argparse.ArgumentParser(description="Profile a job description")  # describe the tool
    ap.add_argument("description", nargs="?", help="the job description text")  # inline text
    ap.add_argument(
        "--file", type=Path, help="read the description from a file instead"
    )  # or a file
    ap.add_argument(
        "--must-have", action="append", default=[], help="a must-have skill; repeat for several"
    )  # optional
    args = ap.parse_args()  # read the options
    text = (
        args.file.read_text(encoding="utf-8") if args.file else args.description
    )  # where the text comes from
    if not text:  # nothing given
        ap.error("give a description or --file")  # usage error
    result = profile_job(text, args.must_have or None)  # run it
    p = result.profile.profile  # the profile content
    print(
        f"level: {p.level.value}  confidence: {p.confidence}  decided by: {result.profile.level_source.value}"
    )  # the decision
    print(f"needs confirmation: {result.needs_confirmation}")  # whether a person should check
    print(
        f"rules said: {result.rules.level.value if result.rules.level else 'unsure'} ({result.rules.confidence}) {result.rules.evidence}"
    )  # the rule layer
    print(f"evidence: {p.evidence}")  # the evidence used
    print("topics:")  # the search topics
    for topic in p.topics:  # one per line
        print(f"  - {topic}")  # the phrase
    print(f"must-haves: {p.must_haves}")  # skills


if __name__ == "__main__":  # run when executed directly
    main()  # start

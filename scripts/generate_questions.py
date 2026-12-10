import argparse  # command-line options
import time  # measures how long generation takes
from pathlib import Path  # file paths

from ai_interviewer.config import settings  # paths and names
from ai_interviewer.embeddings import OpenRouterEmbeddings  # the embedder that built the index
from ai_interviewer.enums import Level  # junior, mid, senior
from ai_interviewer.ingest import (
    open_collection,
    read_chunks_jsonl,
)  # open the saved index and chunks
from ai_interviewer.profiler import profile_job  # M3
from ai_interviewer.questions import generate_questions  # M5
from ai_interviewer.retrieval import HybridRetriever  # M4


def main() -> None:  # entry point
    ap = argparse.ArgumentParser(
        description="Job description in, interview questions out"
    )  # describe the tool
    ap.add_argument("description", nargs="?", help="the job description text")  # inline text
    ap.add_argument(
        "--file", type=Path, help="read the description from a file instead"
    )  # or a file
    ap.add_argument(
        "--must-have", action="append", default=[], help="a must-have skill; repeat for several"
    )  # optional
    ap.add_argument(
        "--level", choices=[lv.value for lv in Level], help="override the detected level"
    )  # for testing
    args = ap.parse_args()  # read the options
    text = (
        args.file.read_text(encoding="utf-8") if args.file else args.description
    )  # where the text comes from
    if not text:  # nothing given
        ap.error("give a description or --file")  # usage error

    profiled = profile_job(text, args.must_have or None)  # M3: one LLM call
    level = Level(args.level) if args.level else profiled.profile.profile.level  # the level to use
    print(
        f"level={level.value} (decided by {profiled.profile.level_source.value}, needs confirmation: {profiled.needs_confirmation})"
    )  # show the decision
    topics = profiled.profile.profile.topics  # the search topics
    print("topics:", *[f"\n  - {t}" for t in topics])  # show them

    embedder = OpenRouterEmbeddings()  # embeds the topics
    collection = open_collection(
        settings.INDEX_DIR, settings.COLLECTION_NAME, embedder
    )  # open the index
    retrieval = HybridRetriever(
        read_chunks_jsonl(settings.CHUNKS_PATH), collection, embedder
    ).retrieve(topics, level)  # M4
    for t in retrieval.topics:  # show which topics the course covers
        print(f"  {t.best_similarity:.3f} {'WEAK' if t.weak else 'ok  '} {t.topic}")  # status
    if retrieval.abstain:  # stop here
        raise SystemExit(f"abstain: {retrieval.reason}")  # explain

    started = time.time()  # start the clock
    bank = generate_questions(
        level, retrieval
    )  # M5: one LLM call, plus retries only if something is wrong
    print(f"\ngenerated in {time.time() - started:.0f}s")  # how long the call took
    chunk_text = {
        h.chunk.chunk_id: h.chunk for h in retrieval.evidence
    }  # to show where each question came from
    for i, q in enumerate(bank.questions, start=1):  # print each question
        print(
            f"\n{i:>2}. [{q.difficulty.value}{', CORE' if q.core else ''}] {q.text}"
        )  # the question
        print(f"    topic: {q.topic}")  # its topic label
        for point in q.rubric_points:  # its rubric
            print(f"      - {point}")  # one point per line
        print(
            "    sources: "
            + "; ".join(
                f"{chunk_text[c].lesson_id} {chunk_text[c].section}"
                + (f" > {chunk_text[c].subsection}" if chunk_text[c].subsection else "")
                for c in q.source_chunk_ids
            )
        )  # where it came from


if __name__ == "__main__":  # run when executed directly
    main()  # start

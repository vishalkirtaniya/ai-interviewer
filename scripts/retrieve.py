import sys  # command-line arguments

from ai_interviewer.config import settings  # paths and names
from ai_interviewer.embeddings import OpenRouterEmbeddings  # the embedder that built the index
from ai_interviewer.enums import Level  # junior, mid, senior
from ai_interviewer.ingest import (
    open_collection,
    read_chunks_jsonl,
)  # open the saved index and chunks
from ai_interviewer.retrieval import HybridRetriever  # the retriever


def main() -> None:  # entry point
    level = Level(sys.argv[1])  # first argument: junior, mid or senior
    topics = sys.argv[2:]  # the rest: one topic per argument
    embedder = OpenRouterEmbeddings()  # embeds the topics
    collection = open_collection(
        settings.INDEX_DIR, settings.COLLECTION_NAME, embedder
    )  # open the index
    retriever = HybridRetriever(
        read_chunks_jsonl(settings.CHUNKS_PATH), collection, embedder
    )  # build the retriever
    result = retriever.retrieve(topics, level)  # run it
    print(f"level={level.value}  abstain={result.abstain}  {result.reason}\n")  # overall outcome
    for t in result.topics:  # per-topic detail
        print(
            f"topic: {t.topic!r}  best_similarity={t.best_similarity:.3f}  {'WEAK (not covered)' if t.weak else 'ok'}"
        )  # status
    print("\nevidence:")  # the merged list
    for h in result.evidence:  # in the order the generator will see it
        c = h.chunk  # the chunk
        sim = f"{h.similarity:.3f}" if h.similarity is not None else "  -  "  # similarity or a dash
        print(
            f"  {sim} {'+'.join(h.sources):<14} {c.lesson_id} {c.section_type:<8} {'V' if c.volatile else '-'} {c.section} > {c.subsection or '-'}   [{h.topic}]"
        )  # one line each


if __name__ == "__main__":  # run when executed directly
    main()  # start

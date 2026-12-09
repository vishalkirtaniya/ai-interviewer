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
    embedder = OpenRouterEmbeddings()  # embeds the topics
    collection = open_collection(
        settings.INDEX_DIR, settings.COLLECTION_NAME, embedder
    )  # open the index
    retriever = HybridRetriever(
        read_chunks_jsonl(settings.CHUNKS_PATH), collection, embedder
    )  # build the retriever
    for topic in sys.argv[2:]:  # one line group per topic
        t = retriever.retrieve([topic], level).topics[0]  # search this topic alone
        print(
            f"{t.best_similarity:.3f}  {'WEAK' if t.weak else 'ok  '}  {topic!r}"
        )  # score and verdict
        for h in t.hits[:3]:  # the top three, even for weak topics
            sim = (
                f"{h.similarity:.3f}" if h.similarity is not None else "  -  "
            )  # similarity or a dash
            print(
                f"         {sim} {'+'.join(h.sources):<14} {h.chunk.lesson_id} {h.chunk.lesson_title[:34]} > {h.chunk.section} > {h.chunk.subsection or '-'}"
            )  # where it came from


if __name__ == "__main__":  # run when executed directly
    main()  # start

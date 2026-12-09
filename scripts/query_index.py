import sys  # command-line arguments

from ai_interviewer.chunker import (
    THEORY_SECTION_TYPES,
)  # which chunk types the theory round may use
from ai_interviewer.config import settings  # index location and collection name
from ai_interviewer.embeddings import OpenRouterEmbeddings  # the same embedder that built the index
from ai_interviewer.ingest import open_collection  # opens the index after checking it


def main() -> None:  # entry point
    question = " ".join(sys.argv[1:]) or "How does self-consistency work?"  # the search text
    embedder = OpenRouterEmbeddings()  # embeds the question with the same model
    collection = open_collection(
        settings.INDEX_DIR, settings.COLLECTION_NAME, embedder
    )  # open the index
    allowed = ["lesson_card", *THEORY_SECTION_TYPES]  # theory-round chunk types
    result = collection.query(
        query_embeddings=[embedder.embed_query(question)],
        n_results=5,
        where={"section_type": {"$in": allowed}},
    )  # search with a metadata filter
    print(f"query: {question}\n")  # echo the question
    for meta, dist in zip(result["metadatas"][0], result["distances"][0]):  # best match first
        where_from = " > ".join(
            p for p in (meta["lesson_title"], meta["section"], meta["subsection"]) if p
        )  # readable location
        print(
            f"{1 - dist:.3f}  {meta['lesson_id']}  {meta['section_type']:<12} {where_from}"
        )  # similarity = 1 - cosine distance


if __name__ == "__main__":  # run when executed directly
    main()  # start

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from ai_interviewer.chunker import Chunk, build_chunks
from ai_interviewer.clean import clean_lesson
from ai_interviewer.config import settings
from ai_interviewer.manifest import load_manifest
from ai_interviewer.store import Store


class IndexMisMatchError(RuntimeError):
    pass


def collect_chunks(manifest_path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for entry in load_manifest(manifest_path):
        clean = clean_lesson(entry.path.read_text(encoding="utf-8"))
        chunks.extend(build_chunks(clean, entry))
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError(
            "duplicate chunks ids; two chunks have identical content in the same place"
        )
    return chunks


def write_chunks_jsonl(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")
    tmp.replace(path)


def read_chunks_jsonl(path: Path) -> list[Chunk]:
    return [
        Chunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _fingerprint(embedder) -> dict:
    return {"embedding_model": embedder.model, "embedding_dim": embedder.dim}


def _check_fingerprint(index_dir: Path, embedder, rebuild: bool) -> None:
    path = index_dir / "fingerprint.json"
    current = _fingerprint(embedder)
    if path.exists() and not rebuild:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != current:
            raise IndexMisMatchError(
                f"index was built with {saved}, but you are using {current}, Run again with --rebuild"
            )
    path.write_text(json.dumps(current), encoding="utf-8")


def open_collection(index_dir: Path, collection_name: str, embedder):
    path = index_dir / "fingerprint.json"
    if not path.exists():
        raise IndexMisMatchError(f"no index found in {index_dir}.Run the ingestion command first.")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved != _fingerprint(embedder):
        raise IndexMisMatchError(
            f"index was built with {saved}, but you are using {_fingerprint(embedder)}. Rebuild it"
        )
    client = chromadb.PersistentClient(
        path=str(index_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    return client.get_collection(name=collection_name, embedding_function=None)


def _embed_group(
    embedder, texts: list[str]
) -> list[list[float] | None]:  # embed a batch; None marks a rejected text
    tolerant = getattr(
        embedder, "embed_documents_tolerant", None
    )  # the real embedder can isolate rejected texts
    return (
        tolerant(texts) if tolerant else list(embedder.embed_documents(texts))
    )  # simple embedders just embed everything


def build_index(
    manifest_path: Path,
    index_dir: Path,
    chunks_path: Path,
    embedder,
    collection_name: str,
    rebuild: bool = False,
) -> dict:  # main entry point
    started = time.time()  # start the clock
    chunks = collect_chunks(manifest_path)  # clean and chunk everything
    index_dir.mkdir(parents=True, exist_ok=True)  # make sure the folder exists
    _check_fingerprint(index_dir, embedder, rebuild)  # refuse mismatched settings
    client = chromadb.PersistentClient(
        path=str(index_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )  # open the store
    rejected_path = (
        index_dir / "rejected_chunks.json"
    )  # chunks the provider refused, remembered between runs
    if rebuild:  # start from nothing
        try:  # the collection may not exist yet
            client.delete_collection(collection_name)  # remove it
        except Exception:  # nothing to delete
            pass  # fine
        rejected_path.unlink(missing_ok=True)  # forget old rejections, they get another chance
    collection = client.get_or_create_collection(
        name=collection_name, metadata={"hnsw:space": "cosine"}, embedding_function=None
    )  # cosine distance, our own vectors

    rejected: dict[str, str] = (
        json.loads(rejected_path.read_text(encoding="utf-8")) if rejected_path.exists() else {}
    )  # chunk_id -> label
    current = {c.chunk_id for c in chunks}  # IDs that should exist
    rejected = {
        cid: label for cid, label in rejected.items() if cid in current
    }  # drop rejections of chunks that no longer exist
    existing = set(collection.get(include=[])["ids"])  # IDs already indexed
    stale = sorted(existing - current)  # chunks whose lesson text changed or was removed
    for i in range(0, len(stale), 500):  # delete in small groups
        collection.delete(ids=stale[i : i + 500])  # remove them
    todo = [
        c for c in chunks if c.chunk_id not in existing and c.chunk_id not in rejected
    ]  # new or changed chunks, not known rejects

    embedded = 0  # chunks embedded in this run
    batch = settings.EMBED_BATCH_SIZE  # texts per request
    for i in range(0, len(todo), batch):  # one batch at a time
        group = todo[i : i + batch]  # this batch
        vectors = _embed_group(embedder, [c.text for c in group])  # embed it (None = rejected)
        good = [(c, v) for c, v in zip(group, vectors) if v is not None]  # chunks that got a vector
        for c, v in zip(group, vectors):  # report and remember the refused ones
            if v is None:  # refused by the provider
                rejected[c.chunk_id] = f"{c.lesson_id} {c.section}" + (
                    f" > {c.subsection}" if c.subsection else ""
                )  # a readable label
                print(
                    f"  skipped (rejected by the provider's safety screening): {rejected[c.chunk_id]}"
                )  # tell the user
        if good:  # store the successful ones
            collection.upsert(
                ids=[c.chunk_id for c, _ in good],
                embeddings=[v for _, v in good],
                documents=[c.text for c, _ in good],
                metadatas=[c.metadata() for c, _ in good],
            )  # store them
            embedded += len(good)  # count them
        print(f"  processed {min(i + batch, len(todo))}/{len(todo)}")  # progress
        rejected_path.write_text(
            json.dumps(rejected, indent=1), encoding="utf-8"
        )  # save progress so a crash loses nothing

    rejected_path.write_text(json.dumps(rejected, indent=1), encoding="utf-8")  # final list
    write_chunks_jsonl(chunks, chunks_path)  # saved chunks match what is in the index
    return {
        "lessons": len({c.lesson_id for c in chunks}),
        "chunks": len(chunks),
        "embedded": embedded,
        "kept": len(existing & current),
        "rejected": len(rejected),
        "deleted_stale": len(stale),
        "indexed_total": collection.count(),
        "seconds": round(time.time() - started, 1),
    }  # summary=stale[i : i + 500])
    todo = [c for c in chunks if c.chunk_id not in existing]

    batch = settings.EMBED_BATCH_SIZE
    for i in range(0, len(todo), batch):
        group = todo[i : i + batch]
        vectors = embedder.embed_documents([c.text for c in group])
        collection.upsert(
            ids=[c.chunk_id for c in group],
            embeddings=vectors,
            documents=[c.text for c in group],
            metadatas=[c.metadata() for c in group],
        )
        print(f"    embedded {min(i + batch, len(todo))}/{len(todo)}")

    write_chunks_jsonl(chunks, chunks_path)
    return {
        "lessons": len({c.lesson_id for c in chunks}),
        "chunks": len(chunks),
        "embedded": len(todo),
        "kept": len(chunks) - len(todo),
        "deleted_stale": len(stale),
        "indexed_total": collection.count(),
        "seconds": round(time.time() - started, 1),
    }


def main() -> None:  # command-line entry point
    ap = argparse.ArgumentParser(
        description="Build or update the Chroma index from the manifest"
    )  # describe the tool
    ap.add_argument("--manifest", type=Path, default=settings.MANIFEST_PATH)  # lesson list
    ap.add_argument("--rebuild", action="store_true")  # delete and re-embed everything
    ap.add_argument("--dry-run", action="store_true")  # count chunks without calling the API
    args = ap.parse_args()  # read the options
    if args.dry_run:  # no network, no index
        chunks = collect_chunks(args.manifest)  # clean and chunk
        print(
            f"{len(chunks)} chunks from {len({c.lesson_id for c in chunks})} lessons: {dict(Counter(c.section_type for c in chunks))}"
        )  # overview
        print(
            f"about {sum(c.est_tokens for c in chunks)} tokens, {-(-len(chunks) // settings.EMBED_BATCH_SIZE)} requests"
        )  # cost estimate
        return  # stop here
    from ai_interviewer.embeddings import (
        OpenRouterEmbeddings,
    )  # imported here so --dry-run never needs an API key

    summary = build_index(
        args.manifest,
        settings.INDEX_DIR,
        settings.CHUNKS_PATH,
        OpenRouterEmbeddings(),
        settings.COLLECTION_NAME,
        rebuild=args.rebuild,
    )  # run it
    print("done:", summary)  # report
    from ai_interviewer.evals.offline import record_ingest

    print("ingest evals:", record_ingest(Store(), summary))


if __name__ == "__main__":  # run when executed directly
    main()  # start

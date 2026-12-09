import hashlib  # makes deterministic fake vectors

import pytest  # test framework

from ai_interviewer.ingest import (
    IndexMisMatchError,
    build_index,
    open_collection,
    read_chunks_jsonl,
)  # code under test

LESSON = (  # a small lesson with theory and code sections
    "# Demo\n\n> A demo lesson. More.\n\n**Type:** Build\n\n## Learning Objectives\n\n- Explain X\n\n"
    "## The Problem\n\n"
    + "alpha " * 100
    + "\n\n## The Concept\n\n### Idea\n\n"
    + "beta " * 100
    + "\n\n"
    "## Build It\n\n### Step 1\n\n```python\nx = 1\n```\n\n## Key Terms\n\n| Term | Meaning |\n|---|---|\n| Alpha | first |\n"
)


class FakeEmbedder:  # a deterministic stand-in for the API
    def __init__(self, model="fake-1", dim=8):  # model name and vector size
        self.model, self.dim, self.calls = model, dim, 0  # remember them, count texts embedded

    def embed_documents(self, texts):  # embed many texts
        self.calls += len(texts)  # count them
        return [
            [b / 255 for b in hashlib.sha256(t.encode()).digest()[: self.dim]] for t in texts
        ]  # hash bytes as numbers

    def embed_query(self, text):  # embed one text
        return self.embed_documents([text])[0]  # same path as documents


def setup(tmp_path, lesson=LESSON):  # writes a manifest and one lesson file
    (tmp_path / "l.md").write_text(lesson, encoding="utf-8")  # the lesson
    (tmp_path / "manifest.csv").write_text(
        "lesson_id,phase,lesson_no,level,topics,path,include\np1,1,1,junior,demo,l.md,yes\n",
        encoding="utf-8",
    )  # the manifest
    return dict(
        manifest_path=tmp_path / "manifest.csv",
        index_dir=tmp_path / "index",
        chunks_path=tmp_path / "chunks.jsonl",
        collection_name="test_chunks",
    )  # build_index arguments


def test_first_run_indexes_everything(tmp_path):  # the normal case
    args = setup(tmp_path)  # prepare files
    summary = build_index(embedder=FakeEmbedder(), **args)  # first run
    assert (
        summary["embedded"] == summary["chunks"] == summary["indexed_total"] > 0
    )  # all chunks embedded and stored
    assert len(read_chunks_jsonl(args["chunks_path"])) == summary["chunks"]  # saved for BM25
    assert (args["index_dir"] / "fingerprint.json").exists()  # fingerprint written


def test_second_run_embeds_nothing(tmp_path):  # resumable and cheap
    args = setup(tmp_path)  # prepare files
    build_index(embedder=FakeEmbedder(), **args)  # first run
    again = FakeEmbedder()  # a fresh counter
    summary = build_index(embedder=again, **args)  # second run
    assert (
        summary["embedded"] == 0 and again.calls == 0 and summary["kept"] == summary["chunks"]
    )  # nothing re-embedded


def test_edited_lesson_replaces_stale_chunks(
    tmp_path,
):  # changed text gets a new chunk and the old one goes
    args = setup(tmp_path)  # prepare files
    build_index(embedder=FakeEmbedder(), **args)  # first run
    old_ids = {c.chunk_id for c in read_chunks_jsonl(args["chunks_path"])}  # IDs before the edit
    (tmp_path / "l.md").write_text(
        LESSON.replace("beta " * 100, "gamma " * 100), encoding="utf-8"
    )  # edit the concept text
    summary = build_index(embedder=FakeEmbedder(), **args)  # second run
    new_ids = {c.chunk_id for c in read_chunks_jsonl(args["chunks_path"])}  # IDs after the edit
    assert summary["embedded"] == 1 and summary["deleted_stale"] == 1  # one chunk replaced
    assert summary["indexed_total"] == len(new_ids) and len(old_ids - new_ids) == 1  # no leftovers


def test_model_change_requires_rebuild(tmp_path):  # never mix embeddings
    args = setup(tmp_path)  # prepare files
    build_index(embedder=FakeEmbedder(model="fake-1"), **args)  # first run
    with pytest.raises(IndexMisMatchError, match="--rebuild"):  # clear fix in the message
        build_index(embedder=FakeEmbedder(model="fake-2"), **args)  # different model
    other = FakeEmbedder(model="fake-2")  # the new model
    summary = build_index(embedder=other, rebuild=True, **args)  # rebuild
    assert (
        summary["embedded"] == summary["chunks"] and other.calls == summary["chunks"]
    )  # everything re-embedded


def test_open_collection_checks_fingerprint(tmp_path):  # retrieval refuses a mismatched index
    args = setup(tmp_path)  # prepare files
    build_index(embedder=FakeEmbedder(), **args)  # build it
    coll = open_collection(args["index_dir"], "test_chunks", FakeEmbedder())  # same settings: fine
    assert coll.count() > 0  # opened
    with pytest.raises(IndexMisMatchError):  # different settings: refused
        open_collection(args["index_dir"], "test_chunks", FakeEmbedder(dim=4))  # wrong dimension


def test_query_finds_the_matching_chunk(tmp_path):  # the stored vectors are usable for search
    args = setup(tmp_path)  # prepare files
    emb = FakeEmbedder()  # the embedder
    build_index(embedder=emb, **args)  # build it
    coll = open_collection(args["index_dir"], "test_chunks", emb)  # open it
    target = next(
        c for c in read_chunks_jsonl(args["chunks_path"]) if c.section_type == "concept"
    )  # one chunk
    hit = coll.query(
        query_embeddings=[emb.embed_query(target.text)],
        n_results=1,
        where={"section_type": "concept"},
    )  # search with its own text
    assert hit["ids"][0][0] == target.chunk_id  # found itself, and the metadata filter works

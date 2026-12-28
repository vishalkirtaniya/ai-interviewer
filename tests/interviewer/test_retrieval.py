import dataclasses  # makes modified copies of the frozen settings
import hashlib  # stable word hashing for the fake embedder
import math  # vector length

from ai_interviewer.config import settings  # real limits, copied and tweaked per test
from ai_interviewer.enums import Level  # junior, mid, senior
from ai_interviewer.ingest import (
    build_index,
    open_collection,
    read_chunks_jsonl,
)  # build and open a small index
from ai_interviewer.retrieval import HybridRetriever, allowed_levels, tokenize  # code under test

DIM = 256  # big enough that unrelated words rarely collide


class BagEmbedder:  # a fake embedder where shared words mean similar vectors
    model, dim = "bag", DIM  # fingerprint values

    def embed_documents(self, texts):  # embed many texts
        return [self.embed_query(t) for t in texts]  # one by one

    def embed_query(self, text):  # words hashed into a normalised count vector
        vec = [0.0] * DIM  # empty vector
        for word in tokenize(text):  # each search word
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += (
                1.0  # count it in its slot
            )
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0  # length, avoid dividing by zero
        return [x / norm for x in vec]  # unit length, like the real model


class RefusingBag(
    BagEmbedder
):  # refuses any text containing "zebracorn", like the provider's screening
    def embed_documents_tolerant(self, texts):  # same interface as the real embedder
        return [None if "zebracorn" in t else self.embed_query(t) for t in texts]  # None = refused


def lesson_text(
    title, words, extra=""
):  # a lesson with several theory chunks about the given words
    def para(i):  # one paragraph, varied by i so chunks differ
        return " ".join(
            f"{words[(i + j) % len(words)]} {words[(i * 2 + j) % len(words)]} notes"
            for j in range(60)
        )  # about 90 tokens

    return (
        f"# {title}\n\n> About {words[0]}.\n\n**Type:** Learn\n\n## The Problem\n\n{para(0)}\n\n## The Concept\n\n"
        f"### One\n\n{para(1)}\n\n### Two\n\n{para(2)}\n\n### Three\n\n{para(3)}\n\n### Four\n\n{para(4)}\n{extra}\n"
    )


A = ["bm25", "dense", "retrieval", "fusion", "rerank", "embedding", "hybrid"]  # lesson A vocabulary
B = [
    "prompt",
    "fewshot",
    "reasoning",
    "temperature",
    "sampling",
    "persona",
    "template",
]  # lesson B vocabulary
C = [
    "docker",
    "container",
    "compose",
    "image",
    "volume",
    "deployment",
    "registry",
]  # lesson C vocabulary


def make_retriever(
    tmp_path, embedder=None, c_level="junior", extra_a="", monkeypatch=None, **overrides
):  # builds a 3-lesson index and a retriever
    embedder = embedder or BagEmbedder()  # default fake embedder
    for name, title, words, extra in (
        ("a", "Hybrid Retrieval", A, extra_a),
        ("b", "Prompting", B, ""),
        ("c", "Docker", C, ""),
    ):  # three lessons
        (tmp_path / f"{name}.md").write_text(
            lesson_text(title, words, extra), encoding="utf-8"
        )  # write each
    (tmp_path / "manifest.csv").write_text(  # the manifest
        "lesson_id,phase,lesson_no,level,topics,path,include\n"
        f"pa,1,1,junior,retrieval,a.md,yes\npb,1,2,junior,prompting,b.md,yes\npc,1,3,{c_level},docker,c.md,yes\n",
        encoding="utf-8",
    )
    build_index(
        tmp_path / "manifest.csv",
        tmp_path / "index",
        tmp_path / "chunks.jsonl",
        embedder,
        "test_chunks",
    )  # build the index
    if monkeypatch:  # tweak limits for this test only
        # cutoffs for the fake embedder, independent of the real model's
        overrides = {"MIN_SIMILARITY": 0.25, "MIN_CANDIDATE_SIMILARITY": 0.10, **overrides}
        monkeypatch.setattr(
            "ai_interviewer.retrieval.settings", dataclasses.replace(settings, **overrides)
        )  # copy of the frozen settings
    collection = open_collection(tmp_path / "index", "test_chunks", embedder)  # open it
    return HybridRetriever(
        read_chunks_jsonl(tmp_path / "chunks.jsonl"), collection, embedder
    )  # the retriever


def test_topic_finds_its_own_lesson(tmp_path, monkeypatch):  # the basic case
    r = make_retriever(tmp_path, monkeypatch=monkeypatch, MIN_EVIDENCE_CHUNKS=2).retrieve(
        ["bm25 dense retrieval fusion"], Level.JUNIOR
    )  # search
    assert not r.abstain and r.evidence[0].chunk.lesson_id == "pa"  # right lesson first
    assert r.topics[0].weak is False  # the topic is covered


def test_best_hit_is_found_by_both_searches(tmp_path, monkeypatch):  # fusion rewards agreement
    r = make_retriever(tmp_path, monkeypatch=monkeypatch, MIN_EVIDENCE_CHUNKS=2).retrieve(
        ["bm25 dense retrieval"], Level.JUNIOR
    )  # search
    assert set(r.evidence[0].sources) == {"vector", "keyword"}  # both lists voted for it


def test_off_topic_is_weak_and_abstains(tmp_path):  # nothing in the corpus matches
    r = make_retriever(tmp_path).retrieve(
        ["cooking pasta carbonara recipe"], Level.JUNIOR
    )  # search
    assert r.topics[0].weak and r.abstain and "cooking pasta" in r.reason  # clear reason


def test_topics_are_covered_round_robin(
    tmp_path, monkeypatch
):  # one topic must not crowd out the other
    r = make_retriever(tmp_path, monkeypatch=monkeypatch, MIN_EVIDENCE_CHUNKS=2).retrieve(
        ["bm25 dense retrieval", "prompt reasoning sampling"], Level.JUNIOR
    )  # two topics
    assert {h.chunk.lesson_id for h in r.evidence} == {"pa", "pb"}  # both lessons present
    assert [h.topic for h in r.evidence[:2]] == [
        "bm25 dense retrieval",
        "prompt reasoning sampling",
    ]  # alternating from the start


def test_per_lesson_cap(tmp_path, monkeypatch):  # one lesson cannot take everything
    r = make_retriever(
        tmp_path, monkeypatch=monkeypatch, MIN_EVIDENCE_CHUNKS=1, MAX_CHUNKS_PER_LESSON=2
    ).retrieve(["bm25 dense retrieval fusion rerank"], Level.JUNIOR)  # one topic
    assert len([h for h in r.evidence if h.chunk.lesson_id == "pa"]) == 2  # capped at two


def test_level_filter(tmp_path, monkeypatch):  # a junior interview never sees senior material
    r = make_retriever(
        tmp_path, c_level="senior", monkeypatch=monkeypatch, MIN_EVIDENCE_CHUNKS=2
    )  # lesson C is senior-only
    junior = r.retrieve(["docker container compose"], Level.JUNIOR)  # junior interview
    senior = r.retrieve(["docker container compose"], Level.SENIOR)  # senior interview
    assert junior.abstain and not any(
        h.chunk.lesson_id == "pc" for h in junior.evidence
    )  # nothing from C
    assert senior.evidence[0].chunk.lesson_id == "pc"  # C is available at senior level


def test_chunk_without_a_vector_is_still_found_by_keyword(
    tmp_path, monkeypatch
):  # the provider refused it, BM25 still has it
    extra = "\n### Odd\n\n" + "zebracorn " * 60 + "\n"  # a chunk the fake provider will refuse
    r = make_retriever(
        tmp_path,
        embedder=RefusingBag(),
        extra_a=extra,
        monkeypatch=monkeypatch,
        MIN_EVIDENCE_CHUNKS=1,
    )  # build with refusals
    result = r.search("zebracorn", Level.JUNIOR)  # search for the unique word
    assert (
        result and result[0].sources == ("keyword",) and "zebracorn" in result[0].chunk.text
    )  # found without a vector


def test_tokenizer():  # search words
    assert tokenize("What is chain-of-thought?") == [
        "chain-of-thought"
    ]  # stop words dropped, hyphens kept
    assert tokenize("BM25 and the Dense Retrieval") == ["bm25", "dense", "retrieval"]  # lower case


def test_allowed_levels():  # a level may use itself and everything below
    assert allowed_levels(Level.JUNIOR) == ["junior"] and allowed_levels(Level.SENIOR) == [
        "junior",
        "mid",
        "senior",
    ]  # ordering

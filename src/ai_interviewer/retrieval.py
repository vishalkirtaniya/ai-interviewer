import dataclasses
import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi  # keyword ranking

from ai_interviewer.chunker import THEORY_SECTION_TYPES, Chunk
from ai_interviewer.config import settings
from ai_interviewer.enums import Level
from ai_interviewer.logging_utils import log_call

LEVEL_ORDER = {Level.JUNIOR: 0, Level.MID: 1, Level.SENIOR: 2}
_TOKEN = re.compile(r"[a-z0-9]+(?:[-+.#][a-z0-9]+)*")
_STOP = frozenset(
    "a an and are as at be by for from how in is it of on or that the this to what when which with you your do does".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


def allowed_levels(level: Level) -> list[str]:
    return [lv.value for lv in Level if LEVEL_ORDER[lv] <= LEVEL_ORDER[level]]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    similarity: float | None
    sources: tuple[str, ...]
    topic: str = ""


@dataclass(frozen=True)
class TopicEvidence:
    topic: str
    hits: list[Hit]
    best_similarity: float
    weak: bool


@dataclass(frozen=True)
class RetrievalResult:
    topics: list[TopicEvidence]
    evidence: list[Hit]
    abstain: bool
    reason: str


class HybridRetriever:
    def __init__(
        self, chunks: list[Chunk], collection, embedder, allowed_types=THEORY_SECTION_TYPES
    ):
        self._chunks = {c.chunk_id: c for c in chunks if c.section_type in allowed_types}
        self._order = list(self._chunks)
        self._bm25 = (
            BM25Okapi([tokenize(self._chunks[i].text) for i in self._order])
            if self._order
            else None
        )
        self._collection, self._embedder, self._types = collection, embedder, list(allowed_types)

    def _vector_ranking(self, query: str, levels: list[str]) -> list[tuple[str, float]]:
        where = {"$and": [{"section_type": {"$in": self._types}}, {"level": {"$in": levels}}]}
        res = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=settings.CANDIDATES_PER_QUERY,
            where=where,
        )
        pairs = [
            (cid, 1 - dist)
            for cid, dist in zip(res["ids"][0], res["distances"][0])
            if cid in self._chunks
        ]
        return [(cid, sim) for cid, sim in pairs if sim >= settings.MIN_CANDIDATE_SIMILARITY]

    def _keyword_ranking(self, query: str, levels: list[str]) -> list[str]:
        words = tokenize(query)
        if self._bm25 is None or not words:
            return []
        scores = self._bm25.get_scores(words)
        ranked = sorted(range(len(self._order)), key=lambda i: scores[i], reverse=True)
        ids = [
            self._order[i]
            for i in ranked
            if scores[i] > 0 and self._chunks[self._order[i]].level in levels
        ]
        return ids[: settings.CANDIDATES_PER_QUERY]

    @log_call
    def search(self, query: str, level: Level) -> list[Hit]:
        levels = allowed_levels(level)
        vec = self._vector_ranking(query, levels)
        kw = self._keyword_ranking(query, levels)
        fused: dict[str, float] = {}
        for ranking in ([cid for cid, _ in vec], kw):
            for rank, cid in enumerate(ranking, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (settings.RRF_K + rank)
        sims = dict(vec)
        hits = [
            Hit(
                self._chunks[cid],
                score,
                sims.get(cid),
                tuple(s for s, found in (("vector", cid in sims), ("keyword", cid in kw)) if found),
            )
            for cid, score in fused.items()
        ]
        return sorted(hits, key=lambda h: h.score, reverse=True)
    
    @log_call
    def retrieve(self, topics: list[str], level: Level) -> RetrievalResult:
        per_topic: list[TopicEvidence] = []
        for topic in topics:
            hits = [
                dataclasses.replace(h, topic=topic)
                for h in self.search(topic, level)[: settings.CHUNKS_PER_TOPIC * 2]
            ]
            best = max((h.similarity for h in hits if h.similarity is not None), default=0.0)
            per_topic.append(TopicEvidence(topic, hits, best, weak=best < settings.MIN_SIMILARITY))
        evidence: list[Hit] = []
        used: set[str] = set()
        per_lesson: dict[str, int] = {}
        usable = [t for t in per_topic if not t.weak]
        for position in range(settings.CHUNKS_PER_TOPIC * 2):
            for t in usable:
                if position >= len(t.hits) or len(evidence) >= settings.EVIDENCE_LIMIT:
                    continue
                h = t.hits[position]
                lesson = h.chunk.lesson_id
                if (
                    h.chunk.chunk_id in used
                    or per_lesson.get(lesson, 0) >= settings.MAX_CHUNKS_PER_LESSON
                ):
                    continue
                evidence.append(h)
                used.add(h.chunk.chunk_id)
                per_lesson[lesson] = per_lesson.get(lesson, 0) + 1
        weak_topics = [t.topic for t in per_topic if t.weak]
        if not usable:
            return RetrievalResult(
                per_topic, [], True, f"no topic matches the course material: {weak_topics}"
            )
        if len(evidence) < settings.MIN_EVIDENCE_CHUNKS:
            return RetrievalResult(
                per_topic,
                evidence,
                True,
                f"only {len(evidence)} usable chunks found (need {settings.MIN_EVIDENCE_CHUNKS}); weak topics: {weak_topics}",
            )
        return RetrievalResult(per_topic, evidence, False, "")

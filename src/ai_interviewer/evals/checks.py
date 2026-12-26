"""Code-only checks, one function per stage. Each returns (checks, metrics).

Details never include question or rubric text, so the dashboard cannot leak an unfinished round.
"""

import io
import re
import wave
from collections import Counter

from ai_interviewer.chunker import THEORY_SECTION_TYPES
from ai_interviewer.config import settings
from ai_interviewer.enums import Difficulty
from ai_interviewer.retrieval import allowed_levels, tokenize
from ai_interviewer.scoring import aggregate

from .core import check


def cleaning(results) -> tuple[list, dict]:
    """results: (raw, CleanResult) pairs."""
    from ai_interviewer.clean import clean_lesson

    total = len(results)
    bad = lambda test: sum(1 for raw, r in results if test(raw, r))
    n_title = bad(lambda _, r: not r.title)
    n_drop = bad(lambda _, r: re.search(r"^```(mermaid|figure)", r.text, re.MULTILINE))
    n_sect = bad(
        lambda _, r: re.search(
            r"^## (Ship It|Further Reading)", r.text, re.MULTILINE | re.IGNORECASE
        )
    )
    n_fence = bad(lambda _, r: r.report.get("unclosed_fence"))
    # cleaning already-clean text must change nothing (the title is moved out, so add it back)
    n_idem = bad(
        lambda _, r: clean_lesson(f"# {r.title}\n\n{r.text}").text.strip() != r.text.strip()
    )
    kept = [len(r.text) / max(1, len(raw)) for raw, r in results]
    return [
        check("has_title", not n_title, f"{n_title}/{total} lessons without a title"),
        check("diagrams_removed", not n_drop, f"{n_drop} lessons still hold diagram blocks"),
        check("sections_removed", not n_sect, f"{n_sect} lessons still hold dropped sections"),
        check("fences_closed", not n_fence, f"{n_fence} lessons with an unclosed fence", "warn"),
        check("idempotent", not n_idem, f"{n_idem} lessons change when cleaned twice", "warn"),
        check(
            "keeps_content",
            kept and min(kept) > 0.2,
            f"lowest share kept {min(kept, default=0):.0%}",
            "warn",
        ),
    ], {"lessons": total, "mean_share_kept": round(sum(kept) / max(1, total), 3)}


def chunking(chunks) -> tuple[list, dict]:
    ids = [c.chunk_id for c in chunks]
    lessons = {c.lesson_id for c in chunks}
    cards = Counter(c.lesson_id for c in chunks if c.section_type == "lesson_card")
    big = sum(c.est_tokens > settings.MAX_CHUNK_TOKENS * 1.05 for c in chunks)
    small = sum(c.est_tokens < settings.MIN_CHUNK_TOKENS / 2 for c in chunks)
    theory = {c.lesson_id for c in chunks if c.section_type in THEORY_SECTION_TYPES}
    return [
        check("has_chunks", chunks, f"{len(chunks)} chunks"),
        check("unique_ids", len(ids) == len(set(ids)), f"{len(ids) - len(set(ids))} duplicate IDs"),
        check("one_card_per_lesson", all(cards[x] == 1 for x in lessons)),
        check("size_ceiling", not big, f"{big} chunks above the token limit"),
        check("not_tiny", small <= len(chunks) * 0.05, f"{small} very small chunks", "warn"),
        check(
            "theory_coverage",
            theory == lessons,
            f"{len(lessons - theory)} lessons with no theory chunk",
            "warn",
        ),
    ], {
        "chunks": len(chunks),
        "lessons": len(lessons),
        "types": dict(Counter(c.section_type for c in chunks)),
    }


def index(summary: dict) -> tuple[list, dict]:
    expected = summary["chunks"] - summary.get("rejected", 0)
    return [
        check(
            "index_complete",
            summary["indexed_total"] == expected,
            f"{summary['indexed_total']} indexed, {expected} expected",
        ),
        check(
            "no_rejections",
            not summary.get("rejected"),
            f"{summary.get('rejected', 0)} chunks rejected",
            "warn",
        ),
    ], summary


def profile(result, description: str) -> tuple[list, dict]:
    p = result.profile.profile
    jd = " ".join(description.casefold().split())
    quoted = [e for e in p.evidence if " ".join(e.casefold().split()) in jd]
    from_llm = result.profile.level_source.value == "llm"
    words = set(tokenize(description))
    stray = sum(1 for t in p.topics if not words & set(tokenize(t)))
    conflict = result.rules.level is not None and result.rules.level != p.level
    return [
        check(
            "evidence_in_description",
            not from_llm or not p.evidence or len(quoted) * 2 >= len(p.evidence),
            f"{len(quoted)}/{len(p.evidence)} evidence phrases found word for word",
            "warn",
        ),
        check(
            "topics_grounded",
            not stray,
            f"{stray}/{len(p.topics)} topics share no word with the description",
            "warn",
        ),
        check(
            "agrees_with_rules",
            not conflict,
            "rules and final level differ" if conflict else "",
            "warn",
        ),
        check(
            "confident",
            p.confidence >= settings.HIGH_LEVEL_CONFIDENCE,
            f"confidence {p.confidence:.2f}",
            "warn",
        ),
    ], {
        "level": p.level.value,
        "source": result.profile.level_source.value,
        "topics": len(p.topics),
    }


def retrieval(result, level) -> tuple[list, dict]:
    ev = result.evidence
    per_lesson = Counter(h.chunk.lesson_id for h in ev)
    weak = sum(t.weak for t in result.topics)
    sims = [t.best_similarity for t in result.topics]
    return [
        check(
            "not_abstained",
            not result.abstain,
            "too little material matched" if result.abstain else "",
        ),
        check("enough_evidence", len(ev) >= settings.MIN_EVIDENCE_CHUNKS, f"{len(ev)} chunks"),
        check(
            "all_topics_covered", not weak, f"{weak}/{len(result.topics)} topics are weak", "warn"
        ),
        check("level_filter", all(h.chunk.level in allowed_levels(level) for h in ev)),
        check("theory_only", all(h.chunk.section_type in THEORY_SECTION_TYPES for h in ev)),
        check(
            "lesson_diversity",
            all(n <= settings.MAX_CHUNKS_PER_LESSON for n in per_lesson.values()),
        ),
    ], {
        "chunks": len(ev),
        "lessons": len(per_lesson),
        "mean_best_similarity": round(sum(sims) / max(1, len(sims)), 3),
    }


def question_bank(draft, level) -> tuple[list, dict]:
    qs = draft.questions
    mix, want = Counter(q.difficulty for q in qs), settings.DIFFICULTY_MIX[level]
    off = sum(abs(mix[d] - want[d]) for d in Difficulty) // 2
    core = sum(q.core for q in qs)
    words = [set(tokenize(q.text)) for q in qs]
    dupes = sum(
        len(a & b) / max(1, len(a | b)) >= settings.DUPLICATE_SIMILARITY
        for i, a in enumerate(words)
        for b in words[i + 1 :]
    )
    # a rubric point mostly contained in its question gives the answer away
    leaks = sum(
        1
        for q, w in zip(qs, words)
        for p in q.rubric_points
        if (t := set(tokenize(p))) and len(t & w) / len(t) >= 0.8
    )
    return [
        check("question_count", len(qs) == settings.QUESTION_COUNT, f"{len(qs)} questions"),
        check(
            "difficulty_mix",
            off <= settings.MAX_MIX_DEVIATION,
            f"{off} questions off the target mix",
        ),
        check("exact_mix", not off, f"{off} off", "warn"),
        check(
            "core_count",
            settings.MIN_CORE_QUESTIONS <= core <= settings.MAX_CORE_QUESTIONS,
            f"{core} core",
        ),
        check("no_duplicates", not dupes, f"{dupes} near-duplicate pairs"),
        check(
            "rubric_not_given_away",
            not leaks,
            f"{leaks} rubric points repeat their question",
            "warn",
        ),
    ], {"core": core, "mix": {d.value: mix[d] for d in Difficulty}}


def grounding(draft, evidence) -> tuple[list, dict]:
    """Are cited chunks real evidence, and do rubric words come from them? Needs resolved chunk IDs."""
    texts = {h.chunk.chunk_id: set(tokenize(h.chunk.text)) for h in evidence}
    unknown = sum(1 for q in draft.questions for c in q.source_chunk_ids if c not in texts)
    support = []
    for q in draft.questions:
        source = set().union(*(texts.get(c, set()) for c in q.source_chunk_ids))
        for point in q.rubric_points:
            t = set(tokenize(point))
            support.append(len(t & source) / max(1, len(t)))
    low = sum(s < 0.3 for s in support)
    mean = sum(support) / max(1, len(support))
    return [
        check("citations_exist", not unknown, f"{unknown} unknown chunk citations"),
        check(
            "rubric_supported",
            low <= len(support) * 0.2,
            f"{low}/{len(support)} points share few words with their source",
            "warn",
        ),
    ], {"mean_word_support": round(mean, 3)}


def selection(draft, picked, topics, level, seen) -> tuple[list, dict]:
    mix, want = Counter(q.difficulty for q in draft.questions), settings.DIFFICULTY_MIX[level]
    off = sum(abs(mix[d] - want[d]) for d in Difficulty) // 2
    repeats = sum(1 for q in picked if seen[q["id"]])
    categories = Counter(q["category"] for q in picked)
    return [
        check("uses_your_questions", picked, f"{len(picked)} of {len(draft.questions)} are yours"),
        check(
            "no_generation_needed",
            len(picked) == len(draft.questions),
            f"{len(draft.questions) - len(picked)} generated",
            "warn",
        ),
        check("difficulty_mix", off <= settings.MAX_MIX_DEVIATION, f"{off} off the target mix"),
        check(
            "topic_spread",
            max(categories.values(), default=0) <= 4,
            f"largest topic: {max(categories.values(), default=0)}",
            "warn",
        ),
        check("unseen_first", not repeats, f"{repeats} asked before", "warn"),
    ], {"yours": len(picked), "topics": dict(categories)}


def upload(items, problems) -> tuple[list, dict]:
    from ai_interviewer.bank import support

    weak = [
        q["id"] for q in items if q["key_points"] and support(q["key_points"], q["answer"]) < 0.3
    ]
    return [
        check("valid_file", not problems, "; ".join(problems[:3])),
        check(
            "key_points_present",
            all(q["key_points"] for q in items),
            f"{sum(not q['key_points'] for q in items)} missing",
        ),
        check(
            "key_points_supported",
            not weak,
            f"check against the answer: {', '.join(weak[:8])}",
            "warn",
        ),
    ], {"questions": len(items)}


def answer(*, claimed: int, verified: int, tampered: bool, score: int, needs_followup: bool):
    return [
        check(
            "quotes_verified",
            claimed == verified,
            f"{claimed - verified}/{claimed} claimed points had no real quote",
            "warn",
        ),
        check(
            "no_grader_attack",
            not tampered,
            "text aimed at the grader was removed" if tampered else "",
            "warn",
        ),
        check(
            "score_followup_consistent",
            not (needs_followup and score == settings.MAX_SCORE_SCALE),
            "full score but flagged as unclear",
            "warn",
        ),
    ], {"score": score, "claimed_points": claimed, "verified_points": verified}


_TOTAL = re.compile(r"\b\d{1,3}(?:\.\d+)?\s?%|\b(?:total|overall)\s+score\b", re.IGNORECASE)


def feedback(draft, questions: list[dict], evaluations: list[dict]) -> tuple[list, dict]:
    items = [*draft.pros, *draft.cons, *draft.improvement_areas]
    scores = [e["evaluation"]["score"] for e in evaluations]
    zero = bool(scores) and max(scores) == settings.MIN_SCORE_SCALE
    weak_idx = {e["index"] for e in evaluations if e["evaluation"]["score"] < 3}
    weak_words = set().union(
        *(set(tokenize(q["topic"])) for q in questions if q["index"] in weak_idx)
    )
    advice = set(tokenize(" ".join([*draft.cons, *draft.improvement_areas])))
    rubric = [p.casefold() for q in questions for p in q["rubric_points"]]
    return [
        check(
            "no_total_score",
            not any(_TOTAL.search(i) for i in items),
            "mentions a total or percentage",
        ),
        check(
            "no_repeats",
            len({i.casefold() for i in items}) == len(items),
            "an item appears in two lists",
            "warn",
        ),
        check(
            "no_invented_strengths",
            not (zero and draft.pros),
            "lists strengths although every answer scored zero",
            "warn",
        ),
        check(
            "has_study_advice",
            not weak_idx or draft.improvement_areas,
            "weak answers but nothing to study",
        ),
        check(
            "targets_weak_topics",
            not weak_words or weak_words & advice,
            "advice never names a weak topic",
            "warn",
        ),
        check(
            "no_rubric_copy",
            not any(p in i.casefold() for p in rubric for i in items),
            "copies rubric text",
            "warn",
        ),
    ], {"pros": len(draft.pros), "cons": len(draft.cons), "areas": len(draft.improvement_areas)}


def scoring(questions, evaluations, answers, result) -> tuple[list, dict]:
    card = aggregate(questions, evaluations)
    want = [q["index"] for q in questions]
    zero_skips = all(
        e["evaluation"]["score"] == settings.MIN_SCORE_SCALE
        for e in evaluations
        if not next(a["text"] for a in answers if a["index"] == e["index"])
    )
    return [
        check("total_recomputes", abs(card.weighted_total - result.weighted_total) < 1e-9),
        check("core_rule", card.core_failed == result.core_failed),
        check("every_question_scored_once", sorted(e["index"] for e in evaluations) == want),
        check("every_question_answered", [a["index"] for a in answers] == want),
        check("skips_score_zero", zero_skips),
    ], {"weighted_total": round(result.weighted_total, 4), "passed": result.passed}


def operations(usage) -> tuple[list, dict]:
    return [
        check(
            "within_call_budget", usage.calls <= settings.ROUND_CALL_BUDGET, f"{usage.calls} calls"
        ),
        check(
            "within_token_budget",
            usage.total_tokens <= settings.ROUND_TOKEN_BUDGET,
            f"{usage.total_tokens} tokens",
        ),
        check("no_model_errors", not usage.errors, f"{usage.errors} failed calls", "warn"),
    ], {r.role: {"calls": r.calls, "avg_latency_ms": r.avg_latency_ms} for r in usage.by_role}


def speech(data: bytes) -> tuple[list, dict]:
    with wave.open(io.BytesIO(data)) as w:
        seconds = w.getnframes() / w.getframerate()
        frames = w.readframes(w.getnframes())
    return [
        check("audible", any(frames), "audio is silent"),
        check("plausible_length", 0.5 <= seconds <= 120, f"{seconds:.1f}s"),
    ], {"seconds": round(seconds, 2)}

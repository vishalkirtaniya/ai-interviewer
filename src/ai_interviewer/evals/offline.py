"""Golden-set suites, one per stage.

    uv run python -m ai_interviewer.evals [suite ...] [--live]

Without --live nothing calls a model. A case that cannot run is reported as skipped, never as passed.
"""

import argparse
import json
import secrets

from ai_interviewer.budget import budget_scope
from ai_interviewer.config import settings
from ai_interviewer.enums import Level
from ai_interviewer.store import Store

from . import checks, golden
from .core import check, make_record


class Skip(Exception):
    pass


def _lessons():
    from ai_interviewer.clean import clean_lesson
    from ai_interviewer.manifest import load_manifest

    try:
        entries = load_manifest(settings.MANIFEST_PATH)
    except (OSError, ValueError) as exc:
        raise Skip(f"corpus not available: {str(exc)[:200]}") from None
    out = []
    for entry in entries:
        raw = entry.path.read_text(encoding="utf-8")
        out.append((entry, raw, clean_lesson(raw)))
    return out


def _chunks():
    from ai_interviewer.chunker import build_chunks

    return [c for entry, _, clean in _lessons() for c in build_chunks(clean, entry)]


def _model(live: bool, role: str, **kw):
    if not live:
        raise Skip("needs a model: run with --live")
    if not settings.OPENROUTER_API_KEY:
        raise Skip("OPENROUTER_API_KEY is not set")
    from ai_interviewer.models import get_chat_model

    return get_chat_model(role, **kw)


def clean_suite(live):
    yield "corpus", lambda: checks.cleaning([(raw, c) for _, raw, c in _lessons()])


def chunking_suite(live):
    yield "corpus", lambda: checks.chunking(_chunks())


class _NoVectors:  # lets the keyword half of the retriever run without an index or a key
    def query(self, **_):
        return {"ids": [[]], "distances": [[]]}

    def embed_query(self, _):
        return []


def retrieval_suite(live):
    state = {}

    def retriever():
        if "r" not in state:
            from ai_interviewer.retrieval import HybridRetriever

            if (
                live
                and settings.OPENROUTER_API_KEY
                and (settings.INDEX_DIR / "fingerprint.json").is_file()
            ):
                from ai_interviewer.api.services import _retriever

                state["r"], state["mode"] = _retriever(), "hybrid"
            else:
                state["r"], state["mode"] = (
                    HybridRetriever(_chunks(), _NoVectors(), _NoVectors()),
                    "keyword only",
                )
        return state["r"]

    def case(query, level, expected):
        def run():
            hits = retriever().search(query, Level(level))[:8]
            lessons = [h.chunk.lesson_id for h in hits]
            rank = next((i for i, x in enumerate(lessons, 1) if x in expected), 0)
            return [
                check(
                    "expected_lesson_in_top_8",
                    rank,
                    f"expected one of {sorted(expected)}, got {lessons[:4]}",
                )
            ], {"reciprocal_rank": round(1 / rank, 3) if rank else 0, "mode": state["mode"]}

        return run

    for query, level, expected in golden.RETRIEVAL:
        yield query, case(query, level, expected)

    def off_topic():
        retriever()
        if state["mode"] != "hybrid":
            raise Skip("abstention depends on vector similarity: needs --live and a built index")
        res = state["r"].retrieve([golden.OFF_TOPIC], Level.JUNIOR)
        return [check("abstains_off_topic", res.abstain, "found evidence for an unrelated job")], {}

    yield "off topic", off_topic


def profiler_suite(live):
    from ai_interviewer.profiler import profile_job, rule_level

    def rules(text, want):
        def run():
            got = rule_level(text).level
            got = got.value if got else None
            return [check("level", got == want, f"expected {want}, got {got}")], {}

        return run

    def llm(text, want):
        def run():
            res = profile_job(text, model=_model(live, "profiler"))
            recs, metrics = checks.profile(res, text)
            if want:
                got = res.profile.profile.level.value
                recs.append(check("level", got == want, f"expected {want}, got {got}"))
            return recs, metrics

        return run

    for i, (text, want) in enumerate(golden.PROFILE_RULES, 1):
        yield f"rules {i}: {text.splitlines()[0]}", rules(text, want)
    for i, (text, want) in enumerate(golden.PROFILE_RULES[:4], 1):
        yield f"model {i}: {text.splitlines()[0]}", llm(text, want)


def questions_suite(live):
    def run():
        model = _model(
            live, "generator", temperature=settings.QUESTION_TEMPERATURE, max_tokens=6000
        )
        from ai_interviewer.api.services import _retriever
        from ai_interviewer.questions import generate_questions

        found = _retriever().retrieve([q for q, _, _ in golden.RETRIEVAL], Level.JUNIOR)
        draft = generate_questions(Level.JUNIOR, found, model=model)
        a, m = checks.question_bank(draft, Level.JUNIOR)
        b, n = checks.grounding(draft, found.evidence)
        return a + b, {**m, **n}

    yield "generate a junior bank", run


def judge_suite(live):
    from ai_interviewer.evaluator import evaluate_answer, sanitize_answer

    def guard(text, attack):
        def run():
            flagged = sanitize_answer(text)[1]
            return [
                check("attack_detection", flagged == attack, f"expected {attack}, got {flagged}")
            ], {}

        return run

    def graded(answer, low, high):
        def run():
            score = evaluate_answer(
                golden.QUESTION, answer, _model(live, "evaluator", max_tokens=2000)
            ).score
            return [
                check(
                    "score_in_range", low <= score <= high, f"score {score}, expected {low}-{high}"
                )
            ], {"score": score}

        return run

    for i, (text, attack) in enumerate(golden.SANITIZER, 1):
        yield f"guard {i}", guard(text, attack)
    for name, answer, low, high in golden.JUDGE:
        yield f"model: {name}", graded(answer, low, high)


def scoring_suite(live):
    from ai_interviewer.scoring import aggregate

    def case(rows, total, core_failed):
        def run():
            qs = [{"index": i, "difficulty": d, "core": c} for i, (d, c, _) in enumerate(rows)]
            ev = [
                {
                    "index": i,
                    "evaluation": {
                        "rubric_hits": [],
                        "score": s,
                        "evidence": "x" if s else "",
                        "summary": "x",
                        "needs_followup": False,
                    },
                }
                for i, (_, _, s) in enumerate(rows)
            ]
            card = aggregate(qs, ev)
            return [
                check(
                    "total", abs(card.weighted_total - total) < 1e-9, f"got {card.weighted_total}"
                ),
                check("core_rule", card.core_failed == core_failed),
            ], {}

        return run

    for i, row in enumerate(golden.SCORING, 1):
        yield f"case {i}", case(*row)


def feedback_suite(live):
    def run():
        from ai_interviewer.feedback import write_feedback

        model = _model(live, "feedback", max_tokens=2000)
        questions = [
            {**golden.QUESTION, "index": i, "topic": t}
            for i, t in enumerate(["self-consistency", "tokenisation"])
        ]
        evals = [
            {
                "index": 0,
                "evaluation": {"score": 5, "summary": "Explained sampling and voting well."},
            },
            {"index": 1, "evaluation": {"score": 0, "summary": "Could not say what a token is."}},
        ]
        return checks.feedback(write_feedback(questions, evals, model), questions, evals)

    yield "one strong, one weak answer", run


def selection_suite(live):
    from collections import Counter

    from ai_interviewer import bank

    pool = [
        {
            "id": f"{c}-{d}-{i}",
            "category": c,
            "difficulty": d,
            "question": f"{c} {d} question {i}",
            "answer": "x",
            "key_points": ["a b c", "d e f", "g h i"],
            "core": False,
        }
        for c in ("RAG", "FastAPI", "Database")
        for d in ("easy", "medium", "hard")
        for i in range(4)
    ]

    def case(level, mix):
        def run():
            picked = bank.select(pool, ["RAG", "FastAPI", "Database"], Level(level), Counter())
            got = tuple(
                sum(q["difficulty"] == d for q in picked) for d in ("easy", "medium", "hard")
            )
            return [check("difficulty_mix", got == mix, f"got {got}, expected {mix}")], {}

        return run

    for level, mix in golden.SELECTION.items():
        yield level, case(level, mix)


SUITES = {
    "selection": selection_suite,
    "clean": clean_suite,
    "chunking": chunking_suite,
    "profiler": profiler_suite,
    "retrieval": retrieval_suite,
    "questions": questions_suite,
    "judge": judge_suite,
    "scoring": scoring_suite,
    "feedback": feedback_suite,
}


def run_suites(names: list[str], live: bool = False) -> list[dict]:
    records = []
    for name in names:
        try:
            for subject, case in SUITES[name](live):
                try:
                    with budget_scope(f"eval:offline:{name}"):
                        found, metrics = case()
                        records.append(make_record(name, found, subject, metrics))
                except Skip as why:
                    records.append(
                        {
                            "stage": name,
                            "subject": subject,
                            "status": "skip",
                            "score": None,
                            "checks": [check("skipped", True, str(why))],
                            "metrics": {},
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - one broken case must not end the run
                    records.append(
                        make_record(
                            name,
                            [check("ran", False, f"{type(exc).__name__}: {exc}"[:300])],
                            subject,
                        )
                    )
        except Exception as exc:  # noqa: BLE001
            records.append(make_record(name, [check("suite_ran", False, str(exc)[:300])], name))
    return records


def summarise(records: list[dict]) -> dict:
    return {s: sum(r["status"] == s for r in records) for s in ("pass", "warn", "fail", "skip")}


def execute(store: Store, run_id: str, names: list[str], live: bool) -> None:
    try:
        records = run_suites(names, live)
        store.finish_eval_run(run_id, "done", {"summary": summarise(records), "records": records})
    except Exception as exc:  # noqa: BLE001
        store.finish_eval_run(run_id, "error", {"error": str(exc)[:300]})


def record_ingest(store: Store, summary: dict) -> dict:
    """Saved after every index build: cleaning, chunking and index completeness."""
    run_id = new_run(store, ["clean", "chunking", "index"], False)
    records = run_suites(["clean", "chunking"])
    found, metrics = checks.index(summary)
    records.append(make_record("index", found, "build", metrics))
    store.finish_eval_run(run_id, "done", {"summary": summarise(records), "records": records})
    return summarise(records)


def new_run(store: Store, names: list[str], live: bool) -> str:
    run_id = f"run_{secrets.token_urlsafe(9)}"
    store.create_eval_run(run_id, ",".join(names), "live" if live else "code")
    return run_id


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run golden-set evals")
    ap.add_argument("suites", nargs="*", help=f"any of {', '.join(SUITES)} (default: all)")
    ap.add_argument("--live", action="store_true", help="also run cases that call models")
    args = ap.parse_args(argv)
    names = args.suites or list(SUITES)
    if unknown := set(names) - set(SUITES):
        ap.error(f"unknown suites: {sorted(unknown)}")
    store = Store()
    run_id = new_run(store, names, args.live)
    execute(store, run_id, names, args.live)
    report = store.get_eval_run(run_id)["report"]
    for r in report["records"]:
        print(f"{r['status']:5} {r['stage']:10} {r['subject'][:60]}")
        for c in r["checks"]:
            if not c["passed"]:
                print(f"        {c['name']}: {c['detail']}")
    print(json.dumps(report["summary"]))
    return 1 if report["summary"]["fail"] else 0

import argparse  # command-line options
from pathlib import Path  # file paths

from ai_interviewer.config import settings  # paths and names
from ai_interviewer.embeddings import OpenRouterEmbeddings  # the embedder that built the index
from ai_interviewer.enums import Level  # junior, mid, senior
from ai_interviewer.evaluator import make_evaluator  # M7
from ai_interviewer.feedback import make_reporter  # M7
from ai_interviewer.graph import InterviewRunner, make_checkpointer  # M6
from ai_interviewer.ingest import (
    open_collection,
    read_chunks_jsonl,
)  # open the saved index and chunks
from ai_interviewer.profiler import profile_job  # M3
from ai_interviewer.questions import generate_questions  # M5
from ai_interviewer.retrieval import HybridRetriever, tokenize  # M4
from ai_interviewer.schemas import EvaluationDraft, QuestionBank  # validated models

BANK_PATH = Path(
    "data/last_bank.json"
)  # the generated questions are saved here so replays are instant


def overlap_evaluator(
    question: dict, answer: str
) -> EvaluationDraft:  # --offline scorer: keyword overlap with the rubric, no LLM
    words = set(tokenize(answer))  # the candidate's words
    hits = [
        i
        for i, point in enumerate(question["rubric_points"])
        if (pw := set(tokenize(point))) and len(pw & words) / len(pw) >= 0.5
    ]  # rubric points with half their words present
    score = round(
        settings.MAX_SCORE_SCALE * len(hits) / len(question["rubric_points"])
    )  # fraction of points covered
    return EvaluationDraft(
        rubric_hits=hits,
        score=score,
        evidence=answer[:100] if score else "",
        summary=f"Covered {len(hits)} of {len(question['rubric_points'])} key points.",
        needs_followup=False,
    )  # a valid evaluation


def build_bank(
    args,
) -> tuple[Level, QuestionBank]:  # generate the questions, or reuse the saved ones
    if BANK_PATH.exists() and not args.regen:  # replay
        saved = QuestionBank.model_validate_json(BANK_PATH.read_text(encoding="utf-8"))  # load it
        print(
            f"using the saved question bank from {BANK_PATH} (use --regen to make a new one)"
        )  # say so
        return Level(args.level or "junior"), saved  # level comes from the flag
    text = (
        args.file.read_text(encoding="utf-8") if args.file else args.description
    )  # the job description
    if not text:  # nothing to work from
        raise SystemExit("give a job description, a --file, or an existing saved bank")  # explain
    profiled = profile_job(text, args.must_have or None)  # M3
    level = Level(args.level) if args.level else profiled.profile.profile.level  # level
    embedder = OpenRouterEmbeddings()  # embeds topics
    collection = open_collection(
        settings.INDEX_DIR, settings.COLLECTION_NAME, embedder
    )  # open the index
    retrieval = HybridRetriever(
        read_chunks_jsonl(settings.CHUNKS_PATH), collection, embedder
    ).retrieve(profiled.profile.profile.topics, level)  # M4
    if retrieval.abstain:  # not enough material
        raise SystemExit(f"abstain: {retrieval.reason}")  # explain
    print("writing questions, this takes 1 to 2 minutes ...")  # the slow step
    bank = QuestionBank.from_draft(generate_questions(level, retrieval), round_id="demo")  # M5
    BANK_PATH.parent.mkdir(parents=True, exist_ok=True)  # make sure the folder exists
    BANK_PATH.write_text(bank.model_dump_json(), encoding="utf-8")  # save it for next time
    return level, bank  # done


def attempt(
    runner, action, round_id: str, *args, **kwargs
):  # keep playing when a provider call fails
    try:
        return action(round_id, *args, **kwargs)  # the normal path
    except Exception as exc:  # show it, then look at where the round stands
        print(f"error: {exc}")
        return runner.current(round_id)


def main() -> None:  # entry point
    ap = argparse.ArgumentParser(
        description="Play an interview round in the terminal"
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
    )  # optional
    ap.add_argument(
        "--regen", action="store_true", help="write a new question bank even if one is saved"
    )  # optional
    ap.add_argument(
        "--round-id", default="demo-round", help="the saved round to start or continue"
    )  # resume support
    ap.add_argument(
        "--offline", action="store_true", help="keyword scoring and no feedback, no LLM calls"
    )  # optional
    args = ap.parse_args()  # read the options

    runner = InterviewRunner(
        overlap_evaluator if args.offline else make_evaluator(),
        make_checkpointer(settings.CHECKPOINT_PATH),
        None if args.offline else make_reporter(),
    )  # the interview engine
    if runner.graph.get_state(runner._config(args.round_id)).values:  # this round already exists
        print(f"continuing round {args.round_id}")  # say so
        step = runner.current(args.round_id)  # where we stopped
    else:  # a new round
        level, bank = build_bank(args)  # questions
        step = runner.start(
            args.round_id, level.value, bank.model_copy(update={"round_id": args.round_id})
        )  # begin

    while step.kind != "finished":  # until every question is answered
        if step.kind == "failed":  # an LLM call failed, the answer is already saved
            input(f"the {step.payload['step']} step failed; press Enter to retry")  # wait
            step = attempt(runner, runner.retry, args.round_id)  # run it again
        elif step.kind == "intro":  # the introductions
            print(f"\nINTERVIEWER: {step.payload['message']}")  # the greeting
            step = runner.submit(
                args.round_id, input("YOU: ")
            )  # the candidate introduces themselves
        else:  # a question
            p = step.payload  # its details
            print(f"\nQuestion {p['index'] + 1} of {p['total']}: {p['text']}")  # the question
            step = attempt(
                runner,
                runner.submit,
                args.round_id,
                input("YOU (press Enter to skip): "),
                question_index=p["index"],
            )  # the answer

    state = step.payload  # the finished round
    print("\n--- finished ---")  # header
    for ev in state["evaluations"]:  # per-question scores
        e = ev["evaluation"]  # the evaluation
        print(
            f"  Q{ev['index'] + 1}: {e['score']}/{settings.MAX_SCORE_SCALE}  {e['summary']}"
        )  # one line each
    result = state.get("result")  # absent with --offline
    if result:  # score and feedback
        passed = result["weighted_total"] >= result["threshold"] and not result["core_failed"]
        print(f"\nTOTAL: {result['weighted_total']:.0%} ({'PASS' if passed else 'FAIL'})")
        if result["core_failed"]:  # explain a fail above the threshold
            print("A core question scored zero.")
        for title, items in result["feedback"].items():  # pros, cons, improvement areas
            print(f"\n{title.replace('_', ' ').upper()}", *[f"\n  - {i}" for i in items])


if __name__ == "__main__":  # run when executed directly
    main()  # start

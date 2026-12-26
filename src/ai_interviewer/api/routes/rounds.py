import hashlib
import json
from typing import Annotated

from fastapi import APIRouter, Header
from fastapi.responses import Response

from ai_interviewer.api.errors import ApiError
from ai_interviewer.api.helpers import (
    current_step,
    guard,
    next_round,
    owned_round,
    settle,
    to_out,
)
from ai_interviewer.api.routes.auth import UserDep, require_owner
from ai_interviewer.api.schemas import (
    AnswerIn,
    QuestionResultOut,
    ResultOut,
    StepOut,
    UsageOut,
)
from ai_interviewer.api.services import ServicesDep
from ai_interviewer.config import settings
from ai_interviewer.evals.core import collecting

router = APIRouter(tags=["rounds"])


@router.get(
    "/interviews/{interview_id}/rounds/{round_id}/question",
    response_model=StepOut,
)
def question(
    interview_id: str,
    round_id: str,
    svc: ServicesDep,
    user: UserDep,
):
    require_owner(svc, user, interview_id, "round")
    rnd = owned_round(
        svc,
        interview_id,
        round_id,
    )

    return settle(svc, rnd, current_step(svc, rnd))


@router.post(
    "/interviews/{interview_id}/rounds/{round_id}/answer",
    response_model=StepOut,
)
def answer(
    interview_id: str,
    round_id: str,
    body: AnswerIn,
    svc: ServicesDep,
    user: UserDep,
    idempotency_key: Annotated[str, Header(min_length=8, max_length=100)],
):
    require_owner(svc, user, interview_id, "round")
    rnd = owned_round(
        svc,
        interview_id,
        round_id,
    )

    digest = hashlib.sha256(
        json.dumps([body.question_index, body.text]).encode("utf-8")
    ).hexdigest()

    with svc.locks.hold(round_id):
        saved = svc.store.get_idempotent(
            round_id,
            idempotency_key,
        )

        if saved:
            if saved[0] != digest:
                raise ApiError(
                    422,
                    "this Idempotency-key was already used for a different answer",
                    "idempotency_conflict",
                )
            return Response(
                saved[1],
                media_type="application/json",
                headers={
                    "Idempotent-Replay": "true",
                },
            )
        with guard("Scoring your answer", svc, round_id), collecting(svc.store, round_id):
            step = svc.runner.submit(
                round_id,
                body.text,
                body.question_index,
            )

        out = settle(svc, rnd, step)

        svc.store.save_idempotent(round_id, idempotency_key, digest, out.model_dump_json())

        return out


@router.post(
    "/interviews/{interview_id}/rounds/{round_id}/retry",
    response_model=StepOut,
)
def retry(
    interview_id: str,
    round_id: str,
    svc: ServicesDep,
    user: UserDep,
):
    require_owner(svc, user, interview_id, "round")
    rnd = owned_round(
        svc,
        interview_id,
        round_id,
    )

    with svc.locks.hold(round_id):
        now = svc.runner.current(round_id)

        if now.kind != "failed":
            raise ApiError(
                409,
                "there is nothing to retry",
                "not_failed",
                to_out(now),
            )

        with guard("Scoring your answer", svc, round_id), collecting(svc.store, round_id):
            step = svc.runner.retry(round_id)

        return settle(svc, rnd, step)


@router.get(
    "/interviews/{interview_id}/rounds/{round_id}/result",
    response_model=ResultOut,
)
def result(
    interview_id: str,
    round_id: str,
    svc: ServicesDep,
    user: UserDep,
):
    require_owner(svc, user, interview_id, "round")
    rnd = owned_round(
        svc,
        interview_id,
        round_id,
    )

    step = current_step(svc, rnd)

    if step.kind != "finished":
        raise ApiError(
            409,
            "the round is not finished yet.",
            "round_not_finished",
            to_out(step),
        )

    settle(svc, rnd, step)

    res = svc.store.get_result(round_id)
    bank = svc.store.get_bank(round_id)

    evaluations = {e.question_index: e for e in svc.store.get_evaluations(round_id)}

    questions = [
        QuestionResultOut(
            index=q.index,
            topic=q.draft.topic,
            difficulty=q.draft.difficulty.value,
            core=q.draft.core,
            score=evaluations[q.index].evaluation.score,
            skipped=not evaluations[q.index].answer_text,
            summary=evaluations[q.index].evaluation.summary,
        )
        for q in bank.questions
    ]

    usage = svc.store.usage(round_id)

    return ResultOut(
        round_id=round_id,
        weighted_total=res.weighted_total,
        threshold=res.threshold,
        passed=res.passed,
        core_failed=res.core_failed,
        pros=res.feedback.pros,
        cons=res.feedback.cons,
        improvement_areas=res.feedback.improvement_areas,
        questions=questions,
        next_round=next_round(svc, interview_id, round_id, res),
        usage=UsageOut(
            calls=usage.calls,
            call_budget=settings.ROUND_CALL_BUDGET,
            tokens=usage.total_tokens,
            token_budget=settings.ROUND_TOKEN_BUDGET,
            estimated=usage.estimated_calls > 0,
        ),
    )

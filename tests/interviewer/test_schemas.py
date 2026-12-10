import pytest  # test framework
from pydantic import ValidationError  # error raised when a model rejects input

from ai_interviewer.config import settings  # limits used by the tests
from ai_interviewer.enums import Difficulty, Level, LevelSource, RoundStatus, RoundType  # enums
from ai_interviewer.schemas import (  # every model under test
    Evaluation,
    EvaluationDraft,
    FeedbackDraft,
    JobProfile,
    JobProfileDraft,
    Question,
    QuestionBank,
    QuestionBankDraft,
    QuestionDraft,
    Round,
    RoundResult,
)


# ---------- builders: valid objects that each test can tweak ----------


def make_profile(**over) -> JobProfileDraft:  # valid job profile draft
    data = dict(
        level=Level.MID,
        confidence=0.9,
        evidence=["3 years experience"],
        topics=[
            "retrieval augmented generation pipelines",
            "prompt engineering techniques",
        ],  # descriptive phrases
        must_haves=["python"],
    )  # valid base
    data.update(over)  # apply the test's change
    return JobProfileDraft(**data)  # build it


def make_question(**over) -> QuestionDraft:  # valid question draft
    data = dict(  # valid base
        text="What is self-consistency in prompting?",  # question text
        topic="prompting",  # topic
        difficulty=Difficulty.MEDIUM,  # difficulty
        core=False,  # not core
        rubric_points=[
            "samples several reasoning paths",
            "uses temperature above zero",
            "takes a majority vote",
        ],  # 3 points
        source_chunk_ids=["chunk_1"],  # one source
    )
    data.update(over)  # apply the test's change
    return QuestionDraft(**data)  # build it


def make_bank_draft(count: int | None = None) -> QuestionBankDraft:  # valid bank draft
    n = settings.QUESTION_COUNT if count is None else count  # default to the configured count
    return QuestionBankDraft(
        questions=[make_question(text=f"Question number {i}?") for i in range(n)]
    )  # unique texts


def make_eval(**over) -> EvaluationDraft:  # valid evaluation draft
    data = dict(
        rubric_hits=[0, 2],
        score=4,
        evidence="it samples several paths",
        summary="Good answer, missed temperature",
        needs_followup=False,
    )  # valid base
    data.update(over)  # apply the test's change
    return EvaluationDraft(**data)  # build it


def make_feedback(**over) -> FeedbackDraft:  # valid feedback draft
    data = dict(
        pros=["clear explanations"],
        cons=["vague on trade-offs"],
        improvement_areas=["context engineering"],
    )  # valid base
    data.update(over)  # apply the test's change
    return FeedbackDraft(**data)  # build it


# ---------- job profile ----------


def test_profile_valid():  # a valid profile passes
    assert make_profile().level == Level.MID  # builds without error


def test_profile_empty_topics_rejected():  # topics are required
    with pytest.raises(
        ValidationError, match="topics must have at least one"
    ):  # expect the specific message
        make_profile(topics=[])  # invalid


@pytest.mark.parametrize("bad", [-0.1, 1.1])  # confidence outside 0..1
def test_profile_confidence_range(bad):  # each bad value fails
    with pytest.raises(ValidationError):  # expect rejection
        make_profile(confidence=bad)  # invalid


def test_profile_high_confidence_needs_evidence():  # confident answers must show proof
    with pytest.raises(
        ValidationError, match="evidence is required"
    ):  # expect the specific message
        make_profile(confidence=0.95, evidence=[])  # invalid


def test_profile_low_confidence_without_evidence_ok():  # unsure answers may have no proof
    assert make_profile(confidence=0.2, evidence=[]).confidence == 0.2  # allowed


def test_profile_single_keyword_topic_rejected():  # keywords search badly, so the model must expand them
    with pytest.raises(ValidationError, match="descriptive phrase"):  # expect the specific message
        make_profile(topics=["rag"])  # one word


def test_profile_extra_field_rejected():  # unknown fields are errors
    with pytest.raises(ValidationError):  # expect rejection
        make_profile(salary=100)  # not a field


# ---------- questions and bank ----------


def test_question_valid():  # a valid question passes
    assert make_question().difficulty == Difficulty.MEDIUM  # builds without error


@pytest.mark.parametrize(
    "points", [["a", "b"], ["a", "b", "c", "d", "e", "f"]]
)  # too few and too many
def test_question_rubric_size(points):  # rubric size is enforced
    with pytest.raises(
        ValidationError, match="rubric_points must have"
    ):  # expect the specific message
        make_question(rubric_points=points)  # invalid


def test_question_duplicate_rubric_rejected():  # repeated points are rejected
    with pytest.raises(ValidationError, match="duplicates"):  # expect the specific message
        make_question(
            rubric_points=["same point", "Same Point", "another"]
        )  # duplicate ignoring case


def test_question_needs_source_chunks():  # questions must cite sources
    with pytest.raises(ValidationError, match="at least one chunk"):  # expect the specific message
        make_question(source_chunk_ids=[])  # invalid


def test_question_text_too_long():  # long text is rejected
    with pytest.raises(ValidationError):  # expect rejection
        make_question(text="x" * (settings.MAX_QUESTION_CHARS + 1))  # one character too long


def test_question_blank_text_rejected():  # whitespace-only text becomes empty and fails
    with pytest.raises(ValidationError):  # expect rejection
        make_question(text="   ")  # invalid


def test_bank_valid_and_indexes_assigned():  # our code numbers the questions
    bank = QuestionBank.from_draft(make_bank_draft(), round_id="rnd_1")  # build the stored bank
    assert [q.index for q in bank.questions] == list(range(settings.QUESTION_COUNT))  # 0..n-1


def test_bank_wrong_count_rejected():  # exactly the configured number of questions
    with pytest.raises(ValidationError, match="exactly"):  # expect the specific message
        make_bank_draft(count=settings.QUESTION_COUNT - 1)  # one short


def test_bank_duplicate_text_rejected():  # no repeated questions
    questions = [
        make_question(text="Same question?") for _ in range(settings.QUESTION_COUNT)
    ]  # all identical
    with pytest.raises(ValidationError, match="duplicate"):  # expect the specific message
        QuestionBankDraft(questions=questions)  # invalid


def test_stored_bank_rejects_index_gap():  # indexes must be sequential
    qs = [
        Question(index=i * 2, draft=make_question(text=f"Q{i}?"))
        for i in range(settings.QUESTION_COUNT)
    ]  # gaps
    with pytest.raises(ValidationError, match="no gaps"):  # expect the specific message
        QuestionBank(round_id="rnd_1", questions=qs)  # invalid


# ---------- evaluation ----------


def test_eval_valid_and_normalized():  # valid evaluation and scale maths
    assert make_eval(score=5).normalized_score == 1.0  # top of the scale is 1.0


@pytest.mark.parametrize(
    "bad", [settings.MIN_SCORE_SCALE - 1, settings.MAX_SCORE_SCALE + 1]
)  # below and above
def test_eval_score_range(bad):  # out-of-range scores fail
    with pytest.raises(
        ValidationError, match="score must be between"
    ):  # expect the specific message
        make_eval(score=bad)  # invalid


def test_eval_followup_needs_reason():  # a follow-up must say why
    with pytest.raises(ValidationError, match="followup_reason"):  # expect the specific message
        make_eval(needs_followup=True, followup_reason="")  # invalid


def test_eval_positive_score_needs_evidence():  # points need proof
    with pytest.raises(
        ValidationError, match="evidence is required"
    ):  # expect the specific message
        make_eval(score=3, evidence="")  # invalid


def test_eval_zero_score_without_evidence_ok():  # a zero needs no quote
    assert make_eval(score=0, evidence="", rubric_hits=[]).score == 0  # allowed


def test_eval_duplicate_hits_rejected():  # repeated indexes fail
    with pytest.raises(ValidationError, match="duplicates"):  # expect the specific message
        make_eval(rubric_hits=[1, 1])  # invalid


def test_eval_check_against_rubric():  # indexes must exist in the question's rubric
    ev = make_eval(rubric_hits=[0, 7])  # index 7 does not exist
    with pytest.raises(ValueError, match="outside the rubric"):  # expect the specific message
        ev.check_against(make_question())  # question has only 3 points


def test_eval_answer_length_limit():  # stored evaluation caps the answer size
    with pytest.raises(ValidationError):  # expect rejection
        Evaluation(
            round_id="r",
            question_index=0,
            answer_text="x" * (settings.MAX_ANSWER_CHARS + 1),
            judge_model="m",
            evaluation=make_eval(),
        )  # too long


# ---------- feedback and round result ----------


def test_feedback_needs_a_pro_or_con():  # empty feedback is rejected
    with pytest.raises(
        ValidationError, match="at least one pro or one con"
    ):  # expect the specific message
        make_feedback(pros=[], cons=[])  # invalid


def test_feedback_too_many_items():  # long lists are rejected
    with pytest.raises(ValidationError, match="at most"):  # expect the specific message
        make_feedback(
            pros=[f"p{i}" for i in range(settings.MAX_FEEDBACK_ITEMS + 1)]
        )  # one too many


def test_result_total_range():  # totals are fractions
    with pytest.raises(ValidationError):  # expect rejection
        RoundResult(round_id="r", weighted_total=1.2, feedback=make_feedback())  # invalid


def test_result_passed_logic():  # the gate is derived, not stored
    ok = RoundResult(round_id="r", weighted_total=0.85, feedback=make_feedback())  # above threshold
    low = RoundResult(
        round_id="r", weighted_total=0.79, feedback=make_feedback()
    )  # below threshold
    core = RoundResult(
        round_id="r", weighted_total=0.95, core_failed=True, feedback=make_feedback()
    )  # core zero
    assert (ok.passed, low.passed, core.passed) == (True, False, False)  # expected outcomes


def test_result_passed_cannot_be_set():  # nobody can force a pass
    with pytest.raises(ValidationError):  # extra field rejected
        RoundResult(
            round_id="r", weighted_total=0.1, passed=True, feedback=make_feedback()
        )  # invalid


# ---------- round ----------


def test_theory_round_has_no_parent():  # theory is the first round
    with pytest.raises(ValidationError, match="must not have"):  # expect the specific message
        Round(interview_id="i", round_type=RoundType.THEORY, previous_round_id="rnd_x")  # invalid


def test_technical_round_needs_parent():  # later rounds continue a chain
    with pytest.raises(
        ValidationError, match="needs a previous_round_id"
    ):  # expect the specific message
        Round(interview_id="i", round_type=RoundType.TECHNICAL)  # invalid


def test_round_ids_are_unique():  # random IDs do not collide
    a = Round(interview_id="i", round_type=RoundType.THEORY)  # first round
    b = Round(interview_id="i", round_type=RoundType.THEORY)  # second round
    assert a.round_id != b.round_id  # different IDs


def test_round_legal_transition():  # in progress can complete
    done = Round(interview_id="i", round_type=RoundType.THEORY).with_status(
        RoundStatus.COMPLETED
    )  # move forward
    assert done.status == RoundStatus.COMPLETED  # status changed


def test_round_illegal_transition():  # completed is final
    done = Round(interview_id="i", round_type=RoundType.THEORY).with_status(
        RoundStatus.COMPLETED
    )  # finish it
    with pytest.raises(ValueError, match="cannot change status"):  # expect the specific message
        done.with_status(RoundStatus.IN_PROGRESS)  # going back is illegal


def test_round_is_frozen():  # stored records cannot be edited in place
    r = Round(interview_id="i", round_type=RoundType.THEORY)  # build a round
    with pytest.raises(ValidationError):  # frozen models reject assignment
        r.status = RoundStatus.COMPLETED  # attempted edit


# ---------- round trip and LLM schema ----------


def test_round_trip_json():  # save and load gives an equal object
    bank = QuestionBank.from_draft(make_bank_draft(), round_id="rnd_1")  # nested stored model
    profile = JobProfile(
        level_source=LevelSource.RULES, profile=make_profile()
    )  # another stored model
    rnd = Round(interview_id="i", round_type=RoundType.THEORY)  # and a round
    assert QuestionBank.model_validate_json(bank.model_dump_json()) == bank  # bank survives
    assert JobProfile.model_validate_json(profile.model_dump_json()) == profile  # profile survives
    assert Round.model_validate_json(rnd.model_dump_json()) == rnd  # round survives


@pytest.mark.parametrize(
    "model", [JobProfileDraft, QuestionBankDraft, EvaluationDraft, FeedbackDraft]
)  # LLM-facing models
def test_draft_models_make_a_json_schema(model):  # the schema we send to the LLM must generate
    schema = model.model_json_schema()  # build the JSON schema
    assert "properties" in schema  # it describes fields

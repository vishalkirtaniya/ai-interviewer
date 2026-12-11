import pytest

from ai_interviewer.scoring import aggregate


def questions(*specs):  # (difficulty, core)
    return [{"index": i, "difficulty": d, "core": c} for i, (d, c) in enumerate(specs)]


def evals(*scores):
    return [
        {
            "index": i,
            "evaluation": {
                "rubric_hits": [],
                "score": s,
                "evidence": "a quote" if s else "",
                "summary": "s",
                "needs_followup": False,
            },
        }
        for i, s in enumerate(scores)
    ]


def test_total_is_difficulty_weighted():
    card = aggregate(questions(("easy", False), ("hard", False)), evals(5, 0))
    assert card.weighted_total == 0.25  # weights 1 and 3


def test_exactly_eighty_percent_is_exactly_the_threshold():
    qs = questions(("easy", False), ("medium", False), ("hard", False))
    assert aggregate(qs, evals(4, 4, 4)).weighted_total == 0.8


def test_core_zero_is_flagged_even_with_a_high_total():
    card = aggregate(questions(("hard", False), ("easy", True)), evals(5, 0))
    assert card.core_failed and card.failed_core_indexes == (1,)


@pytest.mark.parametrize("bad", [evals(5), evals(5, 5, 5), evals(5, 5) + evals(5)])
def test_missing_unknown_or_repeated_evaluations_are_refused(bad):
    with pytest.raises(ValueError):
        aggregate(questions(("easy", False), ("easy", False)), bad)


def test_out_of_range_score_is_refused():
    with pytest.raises(ValueError):
        aggregate(questions(("easy", False)), evals(9))

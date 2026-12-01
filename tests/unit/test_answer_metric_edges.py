"""Edge cases of the abstention metrics, score aggregation and the lexical judge."""

from __future__ import annotations

import pytest

from ragsys.evaluation.answer_metrics import (
    AnswerSample,
    AnswerScore,
    LexicalJudge,
    abstention_metrics,
    aggregate_answer_scores,
)


def sample(
    *, abstained: bool, answerable: bool, answer: str = "a", reference: str = "a"
) -> AnswerSample:
    return AnswerSample("q", answer, ["context"], reference, abstained, answerable)


def test_abstention_metrics_omit_undefined_ratios() -> None:
    assert abstention_metrics([]) == {}
    only_answerable = abstention_metrics([sample(abstained=False, answerable=True)])
    assert only_answerable == {"false_abstain_rate": 0.0}


def test_abstaining_on_everything_is_precise_only_about_unanswerable_items() -> None:
    samples = [sample(abstained=True, answerable=False), sample(abstained=True, answerable=True)]
    assert abstention_metrics(samples) == {
        "abstain_precision": 0.5,
        "abstain_recall": 1.0,
        "false_abstain_rate": 1.0,
    }


def test_never_abstaining_on_unanswerable_items_gives_zero_recall() -> None:
    metrics = abstention_metrics([sample(abstained=False, answerable=False)])
    assert metrics == {"abstain_recall": 0.0}


def test_aggregate_of_nothing_defined_is_empty() -> None:
    assert aggregate_answer_scores([]) == {}
    assert aggregate_answer_scores([AnswerScore(None, None)]) == {}


async def test_lexical_judge_scores_an_empty_answer_as_zero() -> None:
    (score,) = await LexicalJudge().score([sample(abstained=False, answerable=True, answer="")])
    assert score == AnswerScore(0.0, 0.0)


async def test_lexical_judge_penalises_unsupported_and_wrong_answers() -> None:
    wrong = sample(abstained=False, answerable=True, answer="zebra quartz", reference="alpha beta")
    (score,) = await LexicalJudge().score([wrong])
    assert score.faithfulness == pytest.approx(0.0)
    assert score.correctness == 0.0

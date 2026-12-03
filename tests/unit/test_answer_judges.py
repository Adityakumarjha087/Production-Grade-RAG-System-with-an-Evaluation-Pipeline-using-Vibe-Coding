"""RAGAS judge result mapping and judge factory, with the LLM call stubbed out."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from ragsys.evaluation.answer_metrics import (
    AnswerSample,
    AnswerScore,
    LexicalJudge,
    RagasJudge,
    _num,
    make_judge,
)


def sample(question: str, *, abstained: bool = False, answerable: bool = True) -> AnswerSample:
    return AnswerSample(question, "an answer", ["a context"], "a reference", abstained, answerable)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.5, 0.5), ("0.25", 0.25), (1, 1.0), (float("nan"), None), (None, None), ("n/a", None)],
)
def test_num_coerces_judge_values(value: object, expected: float | None) -> None:
    assert _num(value) == expected


async def test_ragas_scores_only_judgeable_samples_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []

    def fake_evaluate(self: RagasJudge, samples: Sequence[AnswerSample]) -> list[dict[str, float]]:
        seen.append([s.question for s in samples])
        return [
            {"faithfulness": 0.9, "answer_correctness": 0.7},
            {"faithfulness": float("nan"), "answer_correctness": 0.4},
        ]

    monkeypatch.setattr(RagasJudge, "_evaluate", fake_evaluate)
    samples = [
        sample("first"),
        sample("abstained", abstained=True),  # answerable but abstained: scored 0 without a call
        sample("unanswerable", answerable=False),  # not applicable
        sample("last"),
    ]
    scores = await RagasJudge("m").score(samples)
    assert seen == [["first", "last"]]  # the LLM only sees judgeable samples
    assert scores == [
        AnswerScore(0.9, 0.7),
        AnswerScore(None, 0.0),
        AnswerScore(None, None),
        AnswerScore(None, 0.4),  # NaN faithfulness becomes "not applicable"
    ]


async def test_ragas_missing_metric_columns_become_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RagasJudge, "_evaluate", lambda self, samples: [{}])
    assert await RagasJudge("m").score([sample("q")]) == [AnswerScore(None, None)]


def test_make_judge_selects_backend() -> None:
    assert isinstance(make_judge("lexical", "m", None), LexicalJudge)
    assert isinstance(make_judge("ragas", "m", None), RagasJudge)


def test_make_judge_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unknown judge backend: gpt"):
        make_judge("gpt", "m", None)


def test_ragas_evaluate_builds_one_sample_per_input_and_returns_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ragas
    import ragas.metrics

    captured: dict = {}

    class FakeResult:
        def to_pandas(self) -> FakeResult:
            return self

        def to_dict(self, orient: str) -> list[dict[str, float]]:
            assert orient == "records"
            return [{"faithfulness": 0.9, "answer_correctness": 0.7}]

    def fake_evaluate(dataset: object, **kwargs: object) -> FakeResult:
        captured["dataset"], captured["kwargs"] = dataset, kwargs
        return FakeResult()

    judge = RagasJudge("m")
    monkeypatch.setattr(judge, "_llm", lambda: "llm")
    monkeypatch.setattr(ragas, "evaluate", fake_evaluate)
    monkeypatch.setattr(ragas.metrics, "Faithfulness", lambda llm: ("faithfulness", llm))
    monkeypatch.setattr(
        ragas.metrics, "AnswerCorrectness", lambda llm, weights: ("correctness", llm, weights)
    )
    records = judge._evaluate([sample("q1")])
    assert records == [{"faithfulness": 0.9, "answer_correctness": 0.7}]
    (only,) = captured["dataset"].samples
    assert (only.user_input, only.response) == ("q1", "an answer")
    assert only.retrieved_contexts == ["a context"] and only.reference == "a reference"
    kwargs = captured["kwargs"]
    assert kwargs["raise_exceptions"] is False and kwargs["show_progress"] is False
    assert kwargs["metrics"][1] == ("correctness", "llm", [1.0, 0.0])

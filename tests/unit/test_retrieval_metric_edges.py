"""Boundary behaviour of the span-overlap retrieval metrics."""

from __future__ import annotations

import pytest

from ragsys.evaluation.retrieval_metrics import (
    aggregate_retrieval,
    is_relevant,
    recall_at_k,
    reciprocal_rank,
    span_overlap,
)
from tests.unit.test_evaluation import chunk, span


def test_span_overlap_of_disjoint_and_touching_intervals_is_zero() -> None:
    assert span_overlap(0, 10, 20, 30) == 0
    assert span_overlap(0, 10, 10, 20) == 0  # half-open: they only touch
    assert span_overlap(0, 10, 5, 20) == 5


def test_threshold_is_inclusive() -> None:
    assert is_relevant(chunk(0, 100), span(50, 150), threshold=0.5)
    assert not is_relevant(chunk(0, 100), span(51, 151), threshold=0.5)


def test_zero_length_chunk_is_never_relevant() -> None:
    assert not is_relevant(chunk(50, 50), span(0, 100))


def test_recall_ignores_chunks_beyond_k_and_tolerates_short_lists() -> None:
    ranked = [chunk(500, 600), chunk(0, 100)]
    assert recall_at_k(ranked, [span(0, 100)], k=1) == 0.0
    assert recall_at_k(ranked, [span(0, 100)], k=50) == 1.0
    assert recall_at_k([], [span(0, 100)], k=5) == 0.0


def test_reciprocal_rank_uses_the_first_hit_on_any_span() -> None:
    ranked = [chunk(500, 600), chunk(300, 400), chunk(0, 100)]
    assert reciprocal_rank(ranked, [span(0, 100), span(300, 400)]) == pytest.approx(0.5)


def test_aggregate_reports_every_requested_k() -> None:
    runs = [([chunk(0, 100)], [span(0, 100)])]
    assert aggregate_retrieval(runs, [1, 5, 10]) == {
        "recall@1": 1.0,
        "recall@5": 1.0,
        "recall@10": 1.0,
        "mrr": 1.0,
    }

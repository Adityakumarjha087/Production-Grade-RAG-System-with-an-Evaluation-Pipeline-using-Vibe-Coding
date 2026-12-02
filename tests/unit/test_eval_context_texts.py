"""context_texts fetches full chunk text for judging; _NoLLM guards retrieval-only runs."""

from __future__ import annotations

import pytest

from ragsys.config import Settings
from ragsys.evaluation.runner import _NoLLM, context_texts
from ragsys.factory import build_components
from tests.conftest import index_docs, offline_config


@pytest.fixture
def comps(qdrant, sample_docs):
    cfg = offline_config()
    index_docs(sample_docs, cfg, qdrant)
    return build_components(cfg, Settings(_env_file=None), client=qdrant)  # type: ignore[call-arg]


def stored_chunk_ids(comps) -> list[str]:
    points, _ = comps.client.scroll(comps.store.collection, limit=3, with_payload=True)
    return [str(p.payload["chunk_id"]) for p in points if p.payload]


def test_no_chunk_ids_means_no_lookup(comps) -> None:
    assert context_texts(comps, []) == []


def test_returns_full_text_in_the_requested_order(comps) -> None:
    ids = stored_chunk_ids(comps)
    assert len(ids) >= 2
    texts = context_texts(comps, list(reversed(ids)))
    assert len(texts) == len(ids) and all(t for t in texts)
    assert texts == list(reversed(context_texts(comps, ids)))


def test_absent_chunk_id_yields_empty_text_in_place(comps) -> None:
    known = stored_chunk_ids(comps)[0]
    texts = context_texts(comps, ["0" * 32, known])
    assert texts[0] == "" and texts[1]


async def test_retrieval_only_runs_refuse_generation() -> None:
    llm = _NoLLM()
    with pytest.raises(RuntimeError, match="no LLM configured"):
        await llm.complete(system="s")
    with pytest.raises(RuntimeError, match="no LLM configured"):
        llm.stream()

"""Small API helpers: error mapping, request id lookup and model warm-up."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from starlette.requests import Request

from ragsys.api.app import _error_status, _request_id, _warmup


@pytest.mark.parametrize("exc", [ValueError("bug"), KeyError("k"), RuntimeError("boom")])
def test_unexpected_errors_map_to_a_generic_500(exc: Exception) -> None:
    assert _error_status(exc) == (500, "internal_error")


def test_request_id_defaults_to_empty_without_middleware_state() -> None:
    request = Request({"type": "http", "headers": []})
    assert _request_id(request) == ""


def test_request_id_reads_the_id_set_by_the_middleware() -> None:
    request = Request({"type": "http", "headers": [], "state": {"request_id": "abc"}})
    assert _request_id(request) == "abc"


def test_warmup_calls_only_models_that_define_it() -> None:
    calls: list[str] = []

    class Warmable:
        def warmup(self) -> None:
            calls.append("warmed")

    _warmup(SimpleNamespace(embedder=Warmable(), reranker=object()))  # type: ignore[arg-type]
    assert calls == ["warmed"]

"""Index version caching and token usage arithmetic."""

from __future__ import annotations

import pytest

from ragsys.models import Usage
from ragsys.service import IndexVersion


def test_index_version_is_fetched_once_within_the_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("ragsys.service.time.monotonic", lambda: now[0])
    fetched: list[int] = []

    def fetch() -> str:
        fetched.append(1)
        return f"v{len(fetched)}"

    version = IndexVersion(fetch, ttl=30.0)
    assert version() == "v1"
    now[0] += 29.0
    assert version() == "v1"
    now[0] += 2.0  # past the ttl
    assert version() == "v2"
    assert len(fetched) == 2


def test_failed_fetch_reports_unknown_when_nothing_was_ever_read() -> None:
    def broken() -> str:
        raise RuntimeError("store down")

    assert IndexVersion(broken)() == "unknown"


def test_failed_refresh_keeps_the_last_known_version(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr("ragsys.service.time.monotonic", lambda: now[0])
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("store down")
        return "v7"

    version = IndexVersion(flaky, ttl=10.0)
    assert version() == "v7"
    now[0] += 11.0
    assert version() == "v7"  # refresh failed, the old value is still served


def test_usage_adds_every_field() -> None:
    a = Usage(input_tokens=1, output_tokens=2, cache_read_tokens=3, cache_write_tokens=4)
    b = Usage(input_tokens=10, output_tokens=20, cache_read_tokens=30, cache_write_tokens=40)
    assert a + b == Usage(
        input_tokens=11, output_tokens=22, cache_read_tokens=33, cache_write_tokens=44
    )
    assert a + Usage() == a

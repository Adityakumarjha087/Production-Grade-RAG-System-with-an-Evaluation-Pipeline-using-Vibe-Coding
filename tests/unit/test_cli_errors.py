"""CLI commands fail with a readable message when their inputs are missing (no models, no network)."""

from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from ragsys.cli import app
from ragsys.config import PipelineConfig
from ragsys.evaluation.testset import ReviewStatus, load_testset, save_testset
from tests.conftest import offline_config

runner = CliRunner()

KYC_SPEC = (
    "items:\n"
    "  - {qtype: factual, doc: kyc_records, question: 'How long are KYC records kept?',\n"
    "     answer: Eight years., quotes: ['for a period of eight years']}\n"
    "  - {qtype: factual, doc: kyc_records, question: 'Bad quote?', answer: x, quotes: ['no such text here']}\n"
)


def config_file(tmp_path: Path) -> Path:
    cfg: PipelineConfig = offline_config(
        paths={
            "raw_dir": str(tmp_path / "raw"),
            "parsed_dir": str(tmp_path / "parsed"),
            "testset_path": str(tmp_path / "testset.jsonl"),
            "results_dir": str(tmp_path / "results"),
            "llm_cache_dir": str(tmp_path / "llm"),
        }
    )
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    return path


def test_eval_without_approved_items_explains_how_to_proceed(tmp_path: Path) -> None:
    cfg = config_file(tmp_path)
    save_testset(tmp_path / "testset.jsonl", [])
    result = runner.invoke(app, ["eval", "--config", str(cfg)])
    assert result.exit_code != 0
    assert "no approved test items" in result.output


def test_ingest_without_pdfs_names_the_directory(tmp_path: Path) -> None:
    cfg = config_file(tmp_path)
    (tmp_path / "raw").mkdir()
    result = runner.invoke(app, ["ingest", "--config", str(cfg)])
    assert result.exit_code != 0
    assert "no PDFs found" in result.output


def test_testset_stats_on_an_empty_set_reports_zero(tmp_path: Path) -> None:
    cfg = config_file(tmp_path)
    save_testset(tmp_path / "testset.jsonl", [])
    result = runner.invoke(app, ["testset", "stats", "--config", str(cfg)])
    assert result.exit_code == 0
    assert "'total': 0" in result.output


def spec_workspace(tmp_path: Path, sample_pdfs: list[Path]) -> tuple[Path, Path]:
    """A config whose raw dir holds the sample PDFs, plus a spec file with one good and one bad item."""
    cfg = config_file(tmp_path)
    (tmp_path / "raw").mkdir()
    for pdf in sample_pdfs:
        (tmp_path / "raw" / pdf.name).write_bytes(pdf.read_bytes())
    specs = tmp_path / "specs.yaml"
    specs.write_text(KYC_SPEC, encoding="utf-8")
    return cfg, specs


def test_from_specs_writes_pending_items_and_reports_skipped_ones(
    tmp_path: Path, sample_pdfs: list[Path]
) -> None:
    cfg, specs = spec_workspace(tmp_path, sample_pdfs)
    result = runner.invoke(app, ["testset", "from-specs", str(specs), "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert "skipped: quote not found" in result.output
    assert "wrote 1 pending items" in result.output and "(1 skipped)" in result.output
    items = load_testset(tmp_path / "testset.jsonl")
    assert [i.status for i in items] == [ReviewStatus.PENDING]


def test_from_specs_approved_flag_skips_review(tmp_path: Path, sample_pdfs: list[Path]) -> None:
    cfg, specs = spec_workspace(tmp_path, sample_pdfs)
    out = tmp_path / "approved.jsonl"
    result = runner.invoke(
        app,
        [
            "testset",
            "from-specs",
            str(specs),
            "--config",
            str(cfg),
            "--approved",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "wrote 1 approved items" in result.output
    assert [i.status for i in load_testset(out)] == [ReviewStatus.APPROVED]


def test_review_approves_a_pending_item_and_saves_it(
    tmp_path: Path, sample_pdfs: list[Path]
) -> None:
    cfg, specs = spec_workspace(tmp_path, sample_pdfs)
    runner.invoke(app, ["testset", "from-specs", str(specs), "--config", str(cfg)])
    result = runner.invoke(app, ["testset", "review", "--config", str(cfg)], input="a\n")
    assert result.exit_code == 0, result.output
    assert "How long are KYC records kept?" in result.output
    assert [i.status for i in load_testset(tmp_path / "testset.jsonl")] == [ReviewStatus.APPROVED]


def test_sample_data_writes_pdfs_and_an_approved_testset(tmp_path: Path) -> None:
    cfg = config_file(tmp_path)
    out = tmp_path / "raw"
    result = runner.invoke(app, ["sample-data", "--config", str(cfg), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert list(out.glob("*.pdf"))
    assert f"wrote {len(list(out.glob('*.pdf')))} sample PDFs" in result.output
    items = load_testset(tmp_path / "testset.jsonl")
    assert items and all(i.status == ReviewStatus.APPROVED for i in items)


def test_sample_data_can_skip_the_testset(tmp_path: Path) -> None:
    cfg = config_file(tmp_path)
    out = tmp_path / "raw"
    result = runner.invoke(
        app, ["sample-data", "--config", str(cfg), "--out", str(out), "--no-with-testset"]
    )
    assert result.exit_code == 0, result.output
    assert list(out.glob("*.pdf"))
    assert not (tmp_path / "testset.jsonl").exists()


def test_serve_starts_uvicorn_with_the_app_factory(monkeypatch) -> None:
    import uvicorn

    calls: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: calls.append((a, kw)))
    result = runner.invoke(app, ["serve", "--host", "127.0.0.1", "--port", "9001"])
    assert result.exit_code == 0
    assert calls == [
        (
            ("ragsys.api.app:app_factory",),
            {
                "factory": True,
                "host": "127.0.0.1",
                "port": 9001,
                "reload": False,
                "log_config": None,
            },
        )
    ]


def test_fetch_sebi_passes_options_and_prints_the_counts(monkeypatch, tmp_path: Path) -> None:
    from ragsys.devtools import sebi_fetch

    seen: dict = {}

    class FakeFetcher:
        def __init__(self, out: Path, delay: float) -> None:
            seen["out"], seen["delay"] = out, delay

        def run(self, limit: int) -> dict[str, int]:
            seen["limit"] = limit
            return {"downloaded": 2, "failed": 0}

    monkeypatch.setattr(sebi_fetch, "SebiFetcher", FakeFetcher)
    out = tmp_path / "sebi"
    result = runner.invoke(app, ["fetch-sebi", "--limit", "2", "--out", str(out), "--delay", "0.5"])
    assert result.exit_code == 0, result.output
    assert seen == {"out": out, "delay": 0.5, "limit": 2}
    assert "{'downloaded': 2, 'failed': 0}" in result.output
    assert str(out) in result.output


def test_top_level_help_lists_every_command() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("ingest", "query", "eval", "serve", "fetch-sebi", "sample-data", "testset"):
        assert command in result.output
    # the overview in the module docstring names the commands that are easy to miss
    assert "ragsys fetch-sebi" in result.output
    assert "ragsys testset from-specs" in result.output


def test_testset_generate_saves_pending_items_to_the_chosen_path(
    monkeypatch, tmp_path: Path, sample_pdfs: list[Path]
) -> None:
    from ragsys.evaluation import testset as testset_mod
    from ragsys.generation.llm import disk_cache

    seen: dict = {}

    class FakeGenerator:
        def __init__(self, llm: object, seed: int) -> None:
            seen["seed"] = seed

        async def generate(self, docs: list, n: int, mix: dict) -> list:
            seen["n"], seen["docs"], seen["mix"] = n, len(docs), mix
            return []

    monkeypatch.setattr(testset_mod, "TestsetGenerator", FakeGenerator)
    monkeypatch.setattr(disk_cache, "DiskCachedLLM", lambda llm, path: llm)
    cfg, _ = spec_workspace(tmp_path, sample_pdfs)
    out = tmp_path / "generated.jsonl"
    result = runner.invoke(
        app, ["testset", "generate", "--config", str(cfg), "--n", "7", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert seen["n"] == 7 and seen["docs"] == len(sample_pdfs)
    assert round(sum(seen["mix"].values()), 6) == 1.0
    assert out.exists()
    assert f"wrote 0 pending items to {out}" in result.output
    assert "ragsys testset review" in result.output


def test_testset_generate_without_pdfs_names_the_directory(monkeypatch, tmp_path: Path) -> None:
    cfg = config_file(tmp_path)
    result = runner.invoke(app, ["testset", "generate", "--config", str(cfg)])
    assert result.exit_code != 0
    assert "no PDFs found" in result.output

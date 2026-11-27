"""Tests for Phase 10 benchmark script and deployment manifests."""

from __future__ import annotations

from pathlib import Path

from shorts_gen.benchmark import format_benchmark_table, run_benchmark


def test_benchmark_generates_timings_and_markdown_table(tmp_path: Path) -> None:
    res = run_benchmark(
        duration_sec=18,
        presets=("ultrafast", "veryfast"),
        short_edges=(720,),
        include_gpu=False,
        jobs_dir=tmp_path / "bench",
    )
    rows = res["rows"]
    assert len(rows) == 2
    assert {r["preset"] for r in rows} == {"ultrafast", "veryfast"}
    assert rows[0]["resolution"] == "720x1280"
    assert (tmp_path / "bench" / "benchmark_table.md").exists()
    assert (tmp_path / "bench" / "benchmark_results.json").exists()

    table = format_benchmark_table(rows)
    assert "| Config | Encoder | Preset |" in table
    assert "cpu_ultrafast_720p" in table

"""Unit tests for per-stage timing logger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shorts_gen.app.timing import load_timings, stage_timer


def test_stage_timer_records_and_accumulates(tmp_path: Path) -> None:
    with stage_timer("vid123", "ingest", jobs_dir=tmp_path, metadata={"source": "url"}):
        pass
    with stage_timer("vid123", "transcribe", jobs_dir=tmp_path):
        pass

    timings_file = tmp_path / "vid123" / "timings.json"
    assert timings_file.exists()
    data = json.loads(timings_file.read_text(encoding="utf-8"))
    assert data["video_id"] == "vid123"
    assert set(data["stages"].keys()) == {"ingest", "transcribe"}
    assert data["stages"]["ingest"]["status"] == "ok"
    assert data["stages"]["ingest"]["metadata"] == {"source": "url"}
    assert data["stages"]["ingest"]["wall_seconds"] >= 0.0
    assert data["total_seconds"] >= 0.0


def test_stage_timer_records_error_before_reraising(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with stage_timer("vid_err", "score", jobs_dir=tmp_path):
            raise RuntimeError("boom")

    data = load_timings("vid_err", jobs_dir=tmp_path)
    stage = data["stages"]["score"]
    assert stage["status"] == "error"
    assert "RuntimeError: boom" in stage["error"]
    assert stage["wall_seconds"] >= 0.0


def test_stage_timer_thread_safe_concurrent_writes(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def _run(idx: int) -> None:
        with stage_timer("vid_conc", f"render_clip{idx}", jobs_dir=tmp_path):
            pass

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_run, range(1, 9)))

    data = load_timings("vid_conc", jobs_dir=tmp_path)
    assert set(data["stages"].keys()) == {f"render_clip{i}" for i in range(1, 9)}

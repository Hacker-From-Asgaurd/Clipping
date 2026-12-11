"""Phase 9 end-to-end pipeline, CLI, FastAPI auth/queue, and Gradio UI tests."""

from __future__ import annotations

import json
import subprocess
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from shorts_gen.app.api import create_app
from shorts_gen.app.config import load_settings
from shorts_gen.app.pipeline import cleanup_old_jobs, create_clips_zip, run_pipeline
from shorts_gen.app.ui import build_gradio_blocks, format_ui_outputs
from shorts_gen.cli import main as cli_main


def _make_e2e_video(path: Path, duration: int = 36) -> None:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=640x360:rate=25",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_end_to_end_pipeline_produces_n_clips_zip_and_timings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "demo_36s.mp4"
    _make_e2e_video(src, duration=36)

    @dataclass
    class _W:
        word: str
        start: float
        end: float

    @dataclass
    class _Seg:
        start: float
        end: float
        text: str
        words: list[_W]

    @dataclass
    class _Info:
        language: str
        duration: float

    class _FakeWhisper:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def transcribe(self, audio: str, **kwargs: Any):
            segs = []
            for idx in range(0, 35, 5):
                ws = [
                    _W("Funny", idx + 0.1, idx + 0.9),
                    _W("clip", idx + 1.0, idx + 1.8),
                    _W("moment!", idx + 1.9, idx + 3.8),
                ]
                segs.append(_Seg(idx + 0.1, idx + 3.8, "Funny clip moment!", ws))
            return segs, _Info("en", 36.0)

    class _FakeLLM:
        name = "mock_llm"

        def generate(self, prompt: str) -> str:
            # Parse candidate windows right out of prompt so all shortlisted windows are scored.
            marker = "CANDIDATES:\n"
            cands = json.loads(prompt.split(marker, 1)[1])
            scored = [
                {
                    "start": c["start"],
                    "end": c["end"],
                    "score": 9.0 if i == 0 else 7.5,
                    "reason": f"Highlight #{i + 1}",
                }
                for i, c in enumerate(cands)
            ]
            return json.dumps({"clips": scored})

    class _NoFace:
        def detect(self, frame_bgr: np.ndarray):
            return []

    monkeypatch.setenv("ASR_BACKEND", "faster_whisper")
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    jobs_dir = tmp_path / "jobs"

    result = run_pipeline(
        file_path=src,
        count=1,
        ratio="9:16",
        settings=cfg,
        jobs_dir=jobs_dir,
        llm_backend=_FakeLLM(),
        face_detector=_NoFace(),
        model_factory=_FakeWhisper,
    )

    assert result["clip_count"] == 1
    clip_path = Path(result["clips"][0]["output_path"])
    assert clip_path.exists()
    zip_path = Path(result["zip_path"])
    assert zip_path.exists()
    with zipfile.ZipFile(zip_path) as zf:
        assert clip_path.name in zf.namelist()

    assert set(result["timings"]["stages"].keys()) >= {"ingest", "transcribe", "shortlist", "score", "select"}

    # Re-run with cached outputs + CLI --file check.
    exit_code = cli_main(
        [
            "--file",
            str(src),
            "--count",
            "1",
            "--ratio",
            "9:16",
            "--profile",
            "cpu_fast",
            "--jobs-dir",
            str(jobs_dir),
        ]
    )
    assert exit_code == 0


def test_api_rejects_unauthenticated_and_runs_queued_job_with_cleanup(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    fake_clip = tmp_path / "clip_01_9x16.mp4"
    fake_clip.write_bytes(b"mp4-bytes")
    fake_zip = tmp_path / "shorts_9x16.zip"
    with zipfile.ZipFile(fake_zip, "w") as zf:
        zf.write(fake_clip, arcname=fake_clip.name)

    def fake_pipeline(**kwargs: Any) -> dict[str, Any]:
        return {
            "video_id": "abc123",
            "clip_count": 1,
            "clips": [{"rank": 1, "output_path": str(fake_clip)}],
            "zip_path": str(fake_zip),
            "timings": {"total_seconds": 0.1},
        }

    app = create_app(password="secret123", jobs_dir=jobs_dir, pipeline_runner=fake_pipeline, mount_ui=False)

    with TestClient(app) as client:
        # Public health check works.
        assert client.get("/health").status_code == 200

        # Unauthenticated requests must be rejected with 401.
        unauth = client.post("/jobs", json={"url": "https://youtu.be/dQw4w9WgXcQ", "count": 2})
        assert unauth.status_code == 401
        wrong = client.post(
            "/jobs",
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "count": 2},
            headers={"Authorization": "Bearer wrong"},
        )
        assert wrong.status_code == 401

        # Authenticated upload job runs on single-worker queue and cleans up staging file.
        auth_headers = {"Authorization": "Bearer secret123"}
        resp = client.post(
            "/jobs/upload",
            headers=auth_headers,
            files={"file": ("demo.mp4", b"video-bytes", "video/mp4")},
            data={"count": "1", "ratio": "9:16"},
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        status_data: dict[str, Any] = {}
        for _ in range(40):
            r = client.get(f"/jobs/{job_id}", headers=auth_headers)
            assert r.status_code == 200
            status_data = r.json()
            if status_data["status"] in ("done", "error"):
                break
            time.sleep(0.05)

        assert status_data["status"] == "done"
        assert client.get(f"/jobs/{job_id}/zip", headers=auth_headers).status_code == 200
        assert client.get(f"/jobs/{job_id}/clips/{fake_clip.name}", headers=auth_headers).status_code == 200
        # Temporary staged upload was removed after job completion.
        assert list((jobs_dir / "_uploads").glob("*")) == []


def test_cleanup_old_jobs_and_gradio_blocks_build(tmp_path: Path) -> None:
    for i in range(4):
        d = tmp_path / f"job_{i}"
        d.mkdir()
        (d / "data.txt").write_text("x", encoding="utf-8")
    removed = cleanup_old_jobs(tmp_path, max_age_hours=24.0, keep_latest=2)
    assert len(removed) == 2

    blocks = build_gradio_blocks(jobs_dir=tmp_path)
    assert blocks is not None


def test_auto_mode_all_below_threshold_returns_fallback_clips_and_nonempty_zip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "low_scores_36s.mp4"
    _make_e2e_video(src, duration=36)

    @dataclass
    class _W:
        word: str
        start: float
        end: float

    @dataclass
    class _Seg:
        start: float
        end: float
        text: str
        words: list[_W]

    @dataclass
    class _Info:
        language: str
        duration: float

    class _FakeWhisper:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def transcribe(self, audio: Any, **kwargs: Any):
            segs = []
            for idx in range(0, 35, 5):
                ws = [
                    _W("Quiet", idx + 0.1, idx + 0.9),
                    _W("talk", idx + 1.0, idx + 1.8),
                    _W("here.", idx + 1.9, idx + 3.8),
                ]
                segs.append(_Seg(idx + 0.1, idx + 3.8, "Quiet talk here.", ws))
            return segs, _Info("hi", 36.0)

    class _LowScoreLLM:
        name = "low_mock_llm"

        def generate(self, prompt: str) -> str:
            marker = "CANDIDATES:\n"
            cands = json.loads(prompt.split(marker, 1)[1])
            # All LLM scores <= 2.0/10 so composite S stays well below 0.6 threshold.
            scored = [
                {"start": c["start"], "end": c["end"], "score": 2.0, "reason": "Low-energy banter"}
                for c in cands
            ]
            return json.dumps({"clips": scored})

    class _NoFace:
        def detect(self, frame_bgr: np.ndarray):
            return []

    monkeypatch.setenv("ASR_BACKEND", "faster_whisper")
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    jobs_dir = tmp_path / "jobs"

    result = run_pipeline(
        file_path=src,
        count="auto",
        ratio="9:16",
        settings=cfg,
        jobs_dir=jobs_dir,
        llm_backend=_LowScoreLLM(),
        face_detector=_NoFace(),
        model_factory=_FakeWhisper,
    )

    assert 1 <= result["clip_count"] <= 3
    assert result["low_confidence"] is True
    assert all(c["score"] < cfg.auto_score_threshold for c in result["clips"])
    assert all(c["low_confidence"] is True for c in result["clips"])

    zip_path = Path(result["zip_path"])
    assert zip_path.exists()
    assert zip_path.stat().st_size > 0
    with zipfile.ZipFile(zip_path) as zf:
        assert len(zf.namelist()) == result["clip_count"]

    banner_upd, summary_md, clip_files, out_zip = format_ui_outputs(result)
    assert banner_upd["visible"] is True
    assert "low confidence" in summary_md.lower()
    assert len(clip_files) == result["clip_count"]
    assert out_zip == result["zip_path"]


def test_create_clips_zip_and_ui_reject_zero_or_missing_clips(tmp_path: Path) -> None:
    zip_target = tmp_path / "never_written.zip"
    with pytest.raises(ValueError, match="0 clips"):
        create_clips_zip([], zip_target)
    assert not zip_target.exists()

    with pytest.raises(FileNotFoundError, match="missing or empty"):
        create_clips_zip([tmp_path / "does_not_exist.mp4"], zip_target)
    assert not zip_target.exists()

    banner_upd, summary_md, clip_files, out_zip = format_ui_outputs({"clip_count": 0, "clips": []})
    assert banner_upd["visible"] is True
    assert "warning" in banner_upd["value"].lower()
    assert "0" in summary_md
    assert clip_files == []
    assert out_zip is None


def test_cancel_token_terminates_subprocess_and_ui_stop_button(tmp_path: Path) -> None:
    import sys
    import threading
    from shorts_gen.app.cancel import CancelController, CancelToken, JobCancelledError

    token = CancelToken()
    t = threading.Timer(0.3, token.cancel)
    t.start()
    with pytest.raises(JobCancelledError):
        token.run_subprocess([sys.executable, "-c", "import time; time.sleep(10)"])

    ctrl = CancelController()
    active = ctrl.begin()
    blocks = build_gradio_blocks(jobs_dir=tmp_path, cancel_controller=ctrl)
    banner, summary = blocks._stop_handler()  # type: ignore[attr-defined]
    assert active.is_cancelled() is True
    assert banner["visible"] is True
    assert "cancelled" in banner["value"].lower()
    assert "stopped" in summary.lower()

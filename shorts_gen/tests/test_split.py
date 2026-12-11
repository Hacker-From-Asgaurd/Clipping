"""Tests for Mode 2: Continuous equal-duration splitting (pipeline, UI, API, CLI)."""

from __future__ import annotations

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
from shorts_gen.app.ingest import probe_media
from shorts_gen.app.pipeline import compute_continuous_segments, run_split_pipeline
from shorts_gen.app.ui import build_gradio_blocks, format_ui_outputs
from shorts_gen.cli import main as cli_main


def _make_video(path: Path, duration: int = 35) -> None:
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


def test_compute_continuous_segments_boundaries_and_remainder() -> None:
    exact = compute_continuous_segments(90.0, 30.0)
    assert [(s["part"], s["start"], s["end"]) for s in exact] == [
        (1, 0.0, 30.0),
        (2, 30.0, 60.0),
        (3, 60.0, 90.0),
    ]

    with_rem = compute_continuous_segments(100.0, 30.0, include_remainder=True)
    assert [(s["part"], s["start"], s["end"]) for s in with_rem] == [
        (1, 0.0, 30.0),
        (2, 30.0, 60.0),
        (3, 60.0, 90.0),
        (4, 90.0, 100.0),
    ]

    no_rem = compute_continuous_segments(100.0, 30.0, include_remainder=False)
    assert len(no_rem) == 3

    tiny_tail = compute_continuous_segments(90.4, 30.0, include_remainder=True)
    assert len(tiny_tail) == 3

    short_vid = compute_continuous_segments(12.0, 30.0, include_remainder=False)
    assert [(s["part"], s["start"], s["end"]) for s in short_vid] == [(1, 0.0, 12.0)]

    with pytest.raises(ValueError, match="positive"):
        compute_continuous_segments(0.0, 30.0)
    with pytest.raises(ValueError, match=">= 1.0"):
        compute_continuous_segments(30.0, 0.5)


def test_run_split_pipeline_original_ratio_real_ffmpeg_and_cli(tmp_path: Path) -> None:
    src = tmp_path / "continuous_35s.mp4"
    _make_video(src, duration=35)
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    jobs_dir = tmp_path / "jobs"

    result = run_split_pipeline(
        file_path=src,
        segment_seconds=15.0,
        ratio="original",
        include_remainder=True,
        subtitles=False,
        settings=cfg,
        jobs_dir=jobs_dir,
    )

    assert result["mode"] == "split"
    assert result["ratio"] == "original"
    assert result["clip_count"] == 3
    assert [c["start"] for c in result["clips"]] == [0.0, 15.0, 30.0]
    assert [c["end"] for c in result["clips"]] == [15.0, 30.0, 35.0]

    for clip, expected_dur in zip(result["clips"], [15.0, 15.0, 5.0]):
        out = Path(clip["output_path"])
        assert out.exists()
        meta = probe_media(out)
        streams = {s["codec_type"]: s for s in meta["streams"]}
        assert "video" in streams and "audio" in streams
        assert streams["video"]["width"] == 640
        assert streams["video"]["height"] == 360
        assert abs(float(meta["format"]["duration"]) - expected_dur) < 0.5

    zip_path = Path(result["zip_path"])
    assert zip_path.exists()
    with zipfile.ZipFile(zip_path) as zf:
        assert len(zf.namelist()) == 3

    banner, summary_md, clip_files, out_zip = format_ui_outputs(result)
    assert banner["visible"] is False
    assert "3 continuous part" in summary_md
    assert "Part #1" in summary_md
    assert len(clip_files) == 3
    assert out_zip == result["zip_path"]

    # CLI --mode split works against cached outputs cleanly.
    code = cli_main(
        [
            "--file",
            str(src),
            "--mode",
            "split",
            "--segment-seconds",
            "15",
            "--ratio",
            "original",
            "--profile",
            "cpu_fast",
            "--jobs-dir",
            str(jobs_dir),
        ]
    )
    assert code == 0


def test_run_split_pipeline_9x16_with_subtitles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "split_sub_24s.mp4"
    _make_video(src, duration=24)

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
            return [
                _Seg(0.2, 2.0, "Part one", [_W("Part", 0.2, 1.0), _W("one", 1.1, 2.0)]),
                _Seg(12.2, 14.0, "Part two", [_W("Part", 12.2, 13.0), _W("two", 13.1, 14.0)]),
            ], _Info("en", 24.0)

    class _NoFace:
        def detect(self, frame_bgr: np.ndarray):
            return []

    monkeypatch.setenv("ASR_BACKEND", "faster_whisper")
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    result = run_split_pipeline(
        file_path=src,
        segment_seconds=12.0,
        ratio="9:16",
        subtitles=True,
        settings=cfg,
        jobs_dir=tmp_path / "jobs",
        face_detector=_NoFace(),
        model_factory=_FakeWhisper,
    )
    assert result["clip_count"] == 2
    for clip in result["clips"]:
        assert Path(clip["output_path"]).exists()
        assert Path(clip["ass_path"]).exists()


def test_api_and_ui_split_mode_wiring(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    fake_part = tmp_path / "part_001_original.mp4"
    fake_part.write_bytes(b"mp4")
    fake_zip = tmp_path / "splits_original_30s.zip"
    with zipfile.ZipFile(fake_zip, "w") as zf:
        zf.write(fake_part, arcname=fake_part.name)

    def fake_split(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        return {
            "mode": "split",
            "video_id": "vid123",
            "profile": "cpu_fast",
            "encoder": "libx264",
            "ratio": kwargs["ratio"],
            "segment_seconds": kwargs["segment_seconds"],
            "clip_count": 2,
            "clips": [
                {"rank": 1, "start": 0.0, "end": 30.0, "duration": 30.0, "output_path": str(fake_part)},
                {"rank": 2, "start": 30.0, "end": 50.0, "duration": 20.0, "output_path": str(fake_part)},
            ],
            "zip_path": str(fake_zip),
        }

    app = create_app(
        password="pw",
        jobs_dir=tmp_path / "jobs",
        split_runner=fake_split,
        mount_ui=False,
    )
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer pw"}
        bad = client.post(
            "/jobs",
            headers=headers,
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "mode": "split", "segment_seconds": 0.2},
        )
        assert bad.status_code == 422

        resp = client.post(
            "/jobs",
            headers=headers,
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "mode": "split",
                "segment_seconds": 30,
                "ratio": "Original",
                "include_remainder": True,
                "subtitles": False,
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        for _ in range(30):
            st = client.get(f"/jobs/{job_id}", headers=headers).json()
            if st["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert st["status"] == "done"
        assert st["result"]["mode"] == "split"
        assert captured[0]["segment_seconds"] == 30.0
        assert captured[0]["ratio"] == "original"

    blocks = build_gradio_blocks(jobs_dir=tmp_path, split_runner_fn=fake_split)
    banner, summary, files, out_zip = blocks._split_handler(  # type: ignore[attr-defined]
        "https://youtu.be/dQw4w9WgXcQ",
        None,
        30,
        "Original",
        "cpu_fast",
        True,
        False,
        True,
        "blur_letterbox",
    )
    assert banner["visible"] is False
    assert "2 continuous part" in summary
    assert len(files) == 2
    assert out_zip == str(fake_zip)

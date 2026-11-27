"""Tests for Stage 1 ingestion (URL metadata, upload ingest, and range fetching)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from shorts_gen.app.ingest import extract_video_id, fetch_range, from_upload, from_url, probe_duration


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=12", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/live/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_extract_video_id_youtube_variants(url: str, expected: str) -> None:
    assert extract_video_id(url) == expected


def test_from_url_caches_metadata_heatmap_and_analysis_media(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "--dump-single-json" in cmd:
            payload = {
                "id": "dQw4w9WgXcQ",
                "title": "Demo Clip",
                "duration": 120.0,
                "heatmap": [{"start_time": 10.0, "end_time": 15.0, "value": 0.92}],
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
        out_idx = cmd.index("-o") + 1
        out_path = Path(cmd[out_idx].replace("%(ext)s", "mp4"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-mp4")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    manifest = from_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ", jobs_dir=tmp_path, cmd_runner=fake_runner)
    assert manifest["video_id"] == "dQw4w9WgXcQ"
    assert manifest["has_heatmap"] is True
    assert manifest["heatmap"][0]["value"] == 0.92
    assert Path(manifest["analysis_media_path"]).exists()
    assert Path(manifest["info_json_path"]).exists()
    assert len(calls) == 2

    # Second call hits cache and runs zero external commands.
    cached = from_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ", jobs_dir=tmp_path, cmd_runner=fake_runner)
    assert cached == manifest
    assert len(calls) == 2


def test_fetch_range_url_passes_download_sections(tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        out_idx = cmd.index("-o") + 1
        out_path = Path(cmd[out_idx].replace("%(ext)s", "mp4"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"range-bytes")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    out = fetch_range(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        start=12.5,
        end=32.5,
        video_id="dQw4w9WgXcQ",
        quality=720,
        jobs_dir=tmp_path,
        cmd_runner=fake_runner,
    )
    assert out.exists()
    assert "--download-sections" in seen[0]
    sec_val = seen[0][seen[0].index("--download-sections") + 1]
    assert sec_val == "*12.500-32.500"
    assert "--force-keyframes-at-cuts" in seen[0]


def test_from_upload_and_fetch_range_real_ffmpeg(tmp_path: Path) -> None:
    # Generate a real 10-second synthetic mp4 with ffmpeg to verify upload + range duration ±1 s.
    sample = tmp_path / "synthetic_input.mp4"
    gen = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=10:size=640x360:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(sample),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen.returncode == 0, gen.stderr

    jobs_dir = tmp_path / "jobs"
    manifest = from_upload(sample, video_id="synthetic_10s", jobs_dir=jobs_dir)
    assert manifest["source_type"] == "upload"
    assert abs(manifest["duration"] - 10.0) <= 0.5

    clipped = fetch_range(
        manifest["analysis_media_path"],
        start=2.0,
        end=7.0,
        video_id="synthetic_10s",
        jobs_dir=jobs_dir,
    )
    assert clipped.exists()
    actual_duration = probe_duration(clipped)
    assert abs(actual_duration - 5.0) <= 1.0

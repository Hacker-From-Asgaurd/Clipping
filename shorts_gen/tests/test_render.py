"""Tests for Stage 8 single-pass ffmpeg rendering (x264 and NVENC)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from shorts_gen.app.config import detect_cuda_available, load_settings
from shorts_gen.app.ingest import probe_media
from shorts_gen.app.reframe import plan_reframe
from shorts_gen.app.render import build_render_command, render_clip
from shorts_gen.app.subtitles import generate_subtitles


def _make_av_test_source(path: Path, duration: int = 8) -> None:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=1280x720:rate=30",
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


def test_build_render_command_uses_input_seek_and_profile_encoder(tmp_path: Path) -> None:
    plan = {
        "mode": "center",
        "filter_type": "vf",
        "vf": "crop=w=404:h=720:x=438:y=0,scale=720:1280:flags=lanczos,setsar=1",
    }
    cfg_cpu = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    cmd_cpu = build_render_command("in.mp4", tmp_path / "out.mp4", 12.5, 20.0, plan, cfg_cpu, ass_path=tmp_path / "c.ass")

    assert cmd_cpu.index("-ss") < cmd_cpu.index("-i")
    assert "libx264" in cmd_cpu
    assert "-crf" in cmd_cpu

    cfg_gpu = load_settings(profile_override="gpu_local", cuda_checker=lambda: True)
    cmd_gpu = build_render_command("in.mp4", tmp_path / "out.mp4", 12.5, 20.0, plan, cfg_gpu, ass_path=tmp_path / "c.ass")
    assert cmd_gpu.index("-ss") < cmd_gpu.index("-i")
    assert "h264_nvenc" in cmd_gpu
    assert "-cq" in cmd_gpu
    assert "-hwaccel" in cmd_gpu


def test_render_clip_single_pass_cpu_with_ass_and_audio_sync(tmp_path: Path) -> None:
    src = tmp_path / "source.mp4"
    _make_av_test_source(src, duration=6)

    transcript: dict[str, Any] = {
        "video_id": "ren_cpu",
        "duration": 6.0,
        "segments": [
            {
                "id": 0,
                "start": 2.0,
                "end": 5.0,
                "text": "Clip starts right here!",
                "words": [
                    {"text": "Clip", "start": 2.0, "end": 2.6},
                    {"text": "starts", "start": 2.6, "end": 3.2},
                    {"text": "right", "start": 3.2, "end": 3.9},
                    {"text": "here!", "start": 3.9, "end": 4.8},
                ],
            }
        ],
    }

    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    jobs_dir = tmp_path / "jobs"

    class _NoFace:
        def detect(self, frame_bgr):
            return []

    reframe_plan = plan_reframe(
        src,
        start=2.0,
        end=5.0,
        ratio="9:16",
        video_id="ren_cpu",
        clip_index=1,
        settings=cfg,
        jobs_dir=jobs_dir,
        detector=_NoFace(),
    )
    sub_res = generate_subtitles(
        transcript,
        clip_start=2.0,
        clip_end=5.0,
        ratio="9:16",
        video_id="ren_cpu",
        clip_index=1,
        settings=cfg,
        jobs_dir=jobs_dir,
    )
    out = render_clip(
        input_media=src,
        seek_start=2.0,
        duration=3.0,
        reframe_plan=reframe_plan,
        settings=cfg,
        ass_path=sub_res["ass_path"],
        video_id="ren_cpu",
        clip_index=1,
        ratio="9:16",
        jobs_dir=jobs_dir,
    )
    assert Path(out["output_path"]).exists()
    assert out["has_video"] is True
    assert out["has_audio"] is True
    assert abs(out["duration"] - 3.0) <= 0.35

    meta = probe_media(out["output_path"])
    v_stream = next(s for s in meta["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in meta["streams"] if s["codec_type"] == "audio")
    assert (v_stream["width"], v_stream["height"]) == (720, 1280)
    assert abs(float(v_stream["duration"]) - float(a_stream["duration"])) <= 0.25


def test_render_clip_real_nvenc_on_gpu(tmp_path: Path) -> None:
    if not detect_cuda_available():
        pytest.skip("CUDA not available")

    src = tmp_path / "source_gpu.mp4"
    _make_av_test_source(src, duration=4)

    cfg = load_settings(profile_override="gpu_local")
    jobs_dir = tmp_path / "jobs"
    plan = {
        "mode": "center",
        "filter_type": "vf",
        "vf": "crop=w=404:h=720:x=438:y=0,scale=1080:1920:flags=lanczos,setsar=1",
    }
    out = render_clip(
        input_media=src,
        seek_start=1.0,
        duration=2.0,
        reframe_plan=plan,
        settings=cfg,
        video_id="ren_gpu",
        clip_index=1,
        ratio="9:16",
        jobs_dir=jobs_dir,
    )
    assert out["encoder"] == "h264_nvenc"
    assert Path(out["output_path"]).exists()
    assert abs(out["duration"] - 2.0) <= 0.35

"""Tests for Stage 6 aspect-ratio reframing, EMA smoothing, and fallbacks."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from shorts_gen.app.config import load_settings
from shorts_gen.app.reframe import (
    YuNetFaceDetector,
    build_ffmpeg_video_filter_args,
    ema_smooth_centers,
    plan_reframe,
)


def _make_synthetic_16_9_video(path: Path, duration: int = 3) -> None:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=640x360:rate=25",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_ema_smooth_eliminates_micro_jitter() -> None:
    # Alternating ±1% micro-jitter around 0.50 should stay locked with deadzone + EMA.
    noisy = [(i * 0.4, 0.50 + (0.01 if i % 2 == 0 else -0.01), 0.40) for i in range(10)]
    smoothed = ema_smooth_centers(noisy, alpha=0.25, deadzone_norm=0.015)
    xs = [x for _, x, _ in smoothed]
    assert max(xs) - min(xs) <= 0.02


def test_reframe_face_mode_generates_valid_ffmpeg_filter_across_all_ratios(tmp_path: Path) -> None:
    vid = tmp_path / "sample_16_9.mp4"
    _make_synthetic_16_9_video(vid, duration=3)

    class MovingMockFaceDetector:
        def __init__(self) -> None:
            self.step = 0

        def detect(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
            h, w = frame_bgr.shape[:2]
            # Pan face slowly from left (0.3) to right (0.7) across sampled frames.
            cx = 0.3 + min(0.4, self.step * 0.06)
            self.step += 1
            fw, fh = w * 0.2, h * 0.3
            return [(cx * w - fw / 2, h * 0.2, fw, fh, 0.95)]

    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)

    for ratio, expected_dims in [("9:16", (720, 1280)), ("4:5", (720, 900)), ("1:1", (720, 720)), ("16:9", (1280, 720))]:
        plan = plan_reframe(
            vid,
            start=0.0,
            end=3.0,
            ratio=ratio,
            video_id="reframe_test",
            clip_index=1,
            settings=cfg,
            jobs_dir=tmp_path / "jobs",
            detector=MovingMockFaceDetector(),
            force=True,
        )
        assert (plan["out_width"], plan["out_height"]) == expected_dims
        if ratio == "16:9":
            assert plan["mode"] == "passthrough"
        else:
            assert plan["mode"] == "face"
            assert plan["faces_detected"] > 0

        # Verify generated ffmpeg filter executes cleanly on real video!
        filter_args, map_label = build_ffmpeg_video_filter_args(plan)
        out_mp4 = tmp_path / f"out_{ratio.replace(':', 'x')}.mp4"
        cmd = ["ffmpeg", "-y", "-i", str(vid), *filter_args]
        if map_label:
            cmd.extend(["-map", map_label])
        cmd.extend(["-t", "1", "-c:v", "libx264", "-preset", "ultrafast", str(out_mp4)])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stderr
        assert out_mp4.exists()


def test_reframe_fallbacks_trigger_when_no_face_detected(tmp_path: Path) -> None:
    vid = tmp_path / "no_face.mp4"
    _make_synthetic_16_9_video(vid, duration=2)

    class EmptyDetector:
        def detect(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
            return []

    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)

    blur_plan = plan_reframe(
        vid,
        start=0.0,
        end=2.0,
        ratio="9:16",
        settings=cfg,
        fallback="blur_letterbox",
        detector=EmptyDetector(),
    )
    assert blur_plan["mode"] == "blur_letterbox"
    assert blur_plan["faces_detected"] == 0

    filter_args, map_label = build_ffmpeg_video_filter_args(blur_plan)
    blur_out = tmp_path / "blur_out.mp4"
    cmd = ["ffmpeg", "-y", "-i", str(vid), *filter_args, "-map", str(map_label), "-t", "1", "-c:v", "libx264", "-preset", "ultrafast", str(blur_out)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert blur_out.exists()

    center_plan = plan_reframe(
        vid,
        start=0.0,
        end=2.0,
        ratio="9:16",
        settings=cfg,
        fallback="center",
        detector=EmptyDetector(),
    )
    assert center_plan["mode"] == "center"
    assert center_plan["faces_detected"] == 0


def test_real_yunet_detector_initializes_and_runs() -> None:
    det = YuNetFaceDetector()
    blank = np.zeros((180, 320, 3), dtype=np.uint8)
    assert det.detect(blank) == []


def test_piecewise_expr_has_no_boundary_double_addition() -> None:
    from shorts_gen.app.reframe import build_piecewise_expr

    expr = build_piecewise_expr([(0.0, 700), (2.4, 650), (2.8, 600), (5.2, 620)])
    assert "between(" not in expr

    def eval_expr(t_val: float) -> float:
        env = {
            "t": t_val,
            "lt": lambda a, b: 1.0 if a < b else 0.0,
            "gte": lambda a, b: 1.0 if a >= b else 0.0,
        }
        return float(eval(expr, {"__builtins__": {}}, env))

    assert eval_expr(0.0) == pytest.approx(700.0)
    assert eval_expr(2.4) == pytest.approx(650.0)
    assert eval_expr(2.8) == pytest.approx(600.0)
    assert eval_expr(5.2) == pytest.approx(620.0)
    assert eval_expr(6.0) == pytest.approx(620.0)

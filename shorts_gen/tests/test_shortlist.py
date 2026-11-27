"""Unit tests for Stage 3 sliding-window shortlisting."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from shorts_gen.app.config import load_settings
from shorts_gen.app.shortlist import (
    extract_audio_rms_timeline,
    generate_windows,
    shortlist_candidates,
)


def _make_mock_transcript(duration: float = 120.0) -> dict[str, Any]:
    """Create a 120s mock transcript with a high-energy, punchy peak around 60-90s."""
    segments: list[dict[str, Any]] = []
    t = 0.0
    seg_id = 0
    while t < duration - 1.0:
        is_peak = 60.0 <= t < 90.0
        # Peak has faster speech rate and ?/! punctuation density.
        word_count = 14 if is_peak else 5
        step = 4.0 / word_count
        words = []
        for i in range(word_count):
            w_start = round(t + i * step, 3)
            w_end = round(w_start + step * 0.85, 3)
            if is_peak and i == word_count - 1:
                text = "what?!"
            elif is_peak and i % 4 == 0:
                text = "really!"
            elif i == word_count - 1:
                text = "okay."
            else:
                text = "word"
            words.append({"text": text, "start": w_start, "end": w_end})

        segments.append(
            {
                "id": seg_id,
                "start": words[0]["start"],
                "end": words[-1]["end"],
                "text": " ".join(w["text"] for w in words),
                "words": words,
            }
        )
        seg_id += 1
        t += 5.0

    return {
        "video_id": "mock120",
        "backend": "faster_whisper",
        "language": "en",
        "duration": duration,
        "segments": segments,
    }


def test_generate_windows_respects_bounds_and_stride() -> None:
    windows = generate_windows(duration=90.0, min_clip_sec=15.0, max_clip_sec=45.0, stride_sec=5.0)
    assert len(windows) > 0
    for start, end in windows:
        assert 0.0 <= start < end <= 90.0
        assert 15.0 <= (end - start) <= 45.0


def test_shortlist_returns_top_2n_and_ranks_peak_first(tmp_path: Path) -> None:
    transcript = _make_mock_transcript(120.0)
    manifest = {
        "video_id": "mock120",
        "source_type": "url",
        "duration": 120.0,
        "heatmap": [
            {"start_time": 0.0, "end_time": 60.0, "value": 0.15},
            {"start_time": 60.0, "end_time": 90.0, "value": 0.98},
            {"start_time": 90.0, "end_time": 120.0, "value": 0.20},
        ],
    }
    rms_timeline = [(float(sec), -10.0 if 60 <= sec < 90 else -35.0) for sec in range(120)]
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)

    out = shortlist_candidates(
        manifest=manifest,
        transcript=transcript,
        count=3,
        settings=cfg,
        jobs_dir=tmp_path,
        rms_timeline_override=rms_timeline,
    )
    assert out["target_count"] == 3
    assert out["top_k"] == 6
    assert len(out["candidates"]) == 6
    assert out["has_heatmap"] is True

    top = out["candidates"][0]
    # Top candidate must overlap the 60-90s peak.
    assert top["start"] <= 75.0 and top["end"] >= 70.0
    assert top["heuristic_score"] >= out["candidates"][-1]["heuristic_score"]

    # Cache test: re-running with count=2 uses cached shortlist.json and returns 4 candidates.
    out_2 = shortlist_candidates(
        manifest=manifest,
        transcript=transcript,
        count=2,
        settings=cfg,
        jobs_dir=tmp_path,
    )
    assert len(out_2["candidates"]) == 4


def test_shortlist_works_without_heatmap_using_heuristics(tmp_path: Path) -> None:
    transcript = _make_mock_transcript(120.0)
    manifest = {"video_id": "mock_no_hm", "source_type": "upload", "duration": 120.0, "heatmap": None}
    rms_timeline = [(float(sec), -8.0 if 60 <= sec < 90 else -38.0) for sec in range(120)]
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)

    out = shortlist_candidates(
        manifest=manifest,
        transcript=transcript,
        count="auto",
        settings=cfg,
        jobs_dir=tmp_path,
        rms_timeline_override=rms_timeline,
    )
    # 120s = 2 min -> ceil(2/5) = 1 -> top_k = 2
    assert out["has_heatmap"] is False
    assert out["target_count"] == 1
    assert len(out["candidates"]) == 2
    top = out["candidates"][0]
    assert top["start"] <= 75.0 and top["end"] >= 70.0


def test_extract_audio_rms_timeline_real_ffmpeg(tmp_path: Path) -> None:
    sample = tmp_path / "loud_quiet.wav"
    gen = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            str(sample),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen.returncode == 0, gen.stderr

    timeline = extract_audio_rms_timeline(sample)
    assert len(timeline) >= 2
    assert all(-90.0 <= db <= 0.0 for _, db in timeline)

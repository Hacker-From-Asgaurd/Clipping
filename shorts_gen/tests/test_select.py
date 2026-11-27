"""Unit tests for Stage 5 NMS, sentence snapping, and clip selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from shorts_gen.app.config import load_settings
from shorts_gen.app.select import select_clips


def _make_sentence_transcript(duration: float = 600.0) -> dict[str, Any]:
    """Build a 10-minute transcript with clean 5-second sentences."""
    segments: list[dict[str, Any]] = []
    t = 0.0
    seg_id = 0
    while t < duration:
        words = [
            {"text": "First", "start": round(t + 0.0, 3), "end": round(t + 0.8, 3)},
            {"text": "part", "start": round(t + 0.9, 3), "end": round(t + 1.8, 3)},
            {"text": "of", "start": round(t + 1.9, 3), "end": round(t + 2.6, 3)},
            {"text": "joke.", "start": round(t + 2.7, 3), "end": round(t + 4.4, 3)},
        ]
        segments.append(
            {
                "id": seg_id,
                "start": words[0]["start"],
                "end": words[-1]["end"],
                "text": "First part of joke.",
                "words": words,
            }
        )
        seg_id += 1
        t += 5.0
    return {"video_id": "sel_vid", "duration": duration, "segments": segments}


def test_select_top_n_enforces_nms_gap_snapping_and_duration_bounds(tmp_path: Path) -> None:
    transcript = _make_sentence_transcript(600.0)
    scores = {
        "video_id": "sel_vid",
        "duration": 600.0,
        "clips": [
            {"start": 101.2, "end": 124.0, "score": 0.95, "reason": "Peak 1"},
            # Overlaps / within 10s gap of Peak 1 -> must be suppressed by NMS.
            {"start": 115.0, "end": 139.0, "score": 0.90, "reason": "Too close to Peak 1"},
            {"start": 131.0, "end": 152.0, "score": 0.88, "reason": "Within 10s gap of Peak 1"},
            # Far enough away (>= 10s gap) -> accepted.
            {"start": 200.5, "end": 265.0, "score": 0.82, "reason": "Too long raw (64.5s -> clamped <=45s)"},
            # Too short raw (8s -> clamped >=15s).
            {"start": 350.0, "end": 358.0, "score": 0.75, "reason": "Short punchline"},
        ],
    }
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    result = select_clips(scores, transcript, count=3, settings=cfg, jobs_dir=tmp_path)

    clips = result["clips"]
    assert len(clips) == 3
    assert [c["reason"] for c in clips] == [
        "Peak 1",
        "Too long raw (64.5s -> clamped <=45s)",
        "Short punchline",
    ]

    # Check duration bounds [15, 45] and sentence-boundary alignment.
    for clip in clips:
        assert 15.0 <= clip["duration"] <= 45.0
        assert clip["end"] - clip["start"] == pytest.approx(clip["duration"], abs=1e-3)

    # Verify Peak 1 snapped cleanly to 5s sentence grid (100.0 .. 124.4).
    assert clips[0]["start"] == pytest.approx(100.0, abs=0.2)
    assert clips[0]["end"] == pytest.approx(124.4, abs=0.2)

    # Verify zero overlaps and >= 10s gap across all selected clips.
    ordered = sorted(clips, key=lambda c: c["start"])
    for prev, nxt in zip(ordered, ordered[1:]):
        assert nxt["start"] - prev["end"] >= cfg.min_gap_sec - 1e-6


def test_select_auto_mode_applies_threshold_and_duration_cap(tmp_path: Path) -> None:
    # 600s = 10 min -> ceil(10 / 5) = 2 clips max
    transcript = _make_sentence_transcript(600.0)
    scores = {
        "video_id": "sel_auto",
        "duration": 600.0,
        "clips": [
            {"start": 20.0, "end": 44.0, "score": 0.91, "reason": "C1"},
            {"start": 120.0, "end": 144.0, "score": 0.72, "reason": "C2"},
            {"start": 240.0, "end": 264.0, "score": 0.65, "reason": "C3 (exceeds cap 2)"},
            {"start": 360.0, "end": 384.0, "score": 0.45, "reason": "Below 0.6 threshold"},
        ],
    }
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    result = select_clips(scores, transcript, count="auto", settings=cfg, jobs_dir=tmp_path)

    assert result["requested_count"] == "auto"
    assert result["selected_count"] == 2
    assert [c["reason"] for c in result["clips"]] == ["C1", "C2"]

    # If threshold leaves fewer than cap, only qualifying clips are returned.
    low_scores = {
        "video_id": "sel_auto_low",
        "duration": 600.0,
        "clips": [
            {"start": 20.0, "end": 44.0, "score": 0.68, "reason": "Only qualifying"},
            {"start": 120.0, "end": 144.0, "score": 0.55, "reason": "Below 0.6"},
        ],
    }
    low_res = select_clips(low_scores, transcript, count="auto", settings=cfg, jobs_dir=tmp_path)
    assert low_res["selected_count"] == 1
    assert low_res["low_confidence"] is False
    assert low_res["clips"][0]["reason"] == "Only qualifying"


def test_select_auto_mode_never_returns_zero_when_all_below_threshold(tmp_path: Path) -> None:
    transcript = _make_sentence_transcript(600.0)
    all_below = {
        "video_id": "sel_auto_fallback",
        "duration": 600.0,
        "clips": [
            {"start": 20.0, "end": 44.0, "score": 0.48, "reason": "Best weak candidate"},
            {"start": 120.0, "end": 144.0, "score": 0.41, "reason": "Second weak candidate"},
            {"start": 240.0, "end": 264.0, "score": 0.35, "reason": "Third weak candidate"},
        ],
    }
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    res = select_clips(all_below, transcript, count="auto", settings=cfg, jobs_dir=tmp_path)

    assert 1 <= res["selected_count"] <= 3
    assert res["low_confidence"] is True
    assert all(c["low_confidence"] is True for c in res["clips"])
    assert res["clips"][0]["reason"] == "Best weak candidate"

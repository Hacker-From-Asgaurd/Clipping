"""Tests for Stage 7 ASS subtitle generation, safe margins, 2-line limit, and ffmpeg burn-in."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from shorts_gen.app.config import load_settings
from shorts_gen.app.subtitles import (
    SAFE_MARGIN_RATIOS,
    build_ass_content,
    extract_clip_words,
    ffmpeg_ass_filter_arg,
    generate_subtitles,
    group_words_into_cues,
)


def _sample_transcript() -> dict[str, Any]:
    words = [
        {"text": "This", "start": 10.0, "end": 10.3},
        {"text": "is", "start": 10.3, "end": 10.5},
        {"text": "actually", "start": 10.5, "end": 10.9},
        {"text": "the", "start": 10.9, "end": 11.1},
        {"text": "funniest", "start": 11.1, "end": 11.6},
        {"text": "moment", "start": 11.6, "end": 12.0},
        {"text": "in", "start": 12.0, "end": 12.2},
        {"text": "the", "start": 12.2, "end": 12.4},
        {"text": "entire", "start": 12.4, "end": 12.8},
        {"text": "episode!", "start": 12.8, "end": 13.5},
    ]
    return {
        "video_id": "sub_vid",
        "duration": 20.0,
        "segments": [{"id": 0, "start": 10.0, "end": 13.5, "text": " ".join(w["text"] for w in words), "words": words}],
    }


def test_subtitles_2line_max_safe_margins_and_highlight(tmp_path: Path) -> None:
    transcript = _sample_transcript()
    cfg = load_settings(profile_override="gpu_local", cuda_checker=lambda: True)

    res = generate_subtitles(
        transcript,
        clip_start=10.0,
        clip_end=15.0,
        ratio="9:16",
        video_id="sub_vid",
        clip_index=1,
        highlight=True,
        settings=cfg,
        jobs_dir=tmp_path,
    )
    ass_path = Path(res["ass_path"])
    assert ass_path.exists()
    content = ass_path.read_text(encoding="utf-8")

    assert "PlayResX: 1080" in content
    assert "PlayResY: 1920" in content
    # Safe margins for 9:16 (8%, 12%, 18%): 86, 130, 346
    assert ",86,130,346,1" in content
    assert r"{\c&H0000D7FF&\fscx108\fscy108}" in content

    dialogue_lines = [ln for ln in content.splitlines() if ln.startswith("Dialogue:")]
    assert len(dialogue_lines) == res["word_count"] == 10
    for ln in dialogue_lines:
        # At most one \N means at most 2 lines.
        assert ln.count(r"\N") <= 1

    # Non-highlight mode produces fewer (cue-level) events.
    words = extract_clip_words(transcript, 10.0, 15.0)
    cues = group_words_into_cues(words, ratio="9:16")
    plain_ass, plain_count = build_ass_content(words, 1080, 1920, ratio="9:16", highlight=False)
    assert plain_count == len(cues)
    assert r"\c&H0000D7FF&" not in plain_ass


@pytest.mark.parametrize("ratio", list(SAFE_MARGIN_RATIOS.keys()))
def test_ffmpeg_burns_generated_ass_across_ratios(tmp_path: Path, ratio: str) -> None:
    transcript = _sample_transcript()
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    res = generate_subtitles(
        transcript,
        clip_start=10.0,
        clip_end=14.0,
        ratio=ratio,
        highlight=True,
        settings=cfg,
        out_path=tmp_path / f"sub_{ratio.replace(':', 'x')}.ass",
    )
    w, h = res["out_width"], res["out_height"]
    out_mp4 = tmp_path / f"burned_{ratio.replace(':', 'x')}.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:s={w}x{h}:d=2",
            "-vf",
            ffmpeg_ass_filter_arg(res["ass_path"]),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 1000


def test_identical_word_start_times_never_overlap_dialogues() -> None:
    words = [
        {"text": "Thank", "start": 2.26, "end": 2.26},
        {"text": "you.", "start": 2.26, "end": 2.84},
        {"text": "This", "start": 18.46, "end": 18.46},
        {"text": "is", "start": 18.46, "end": 18.46},
        {"text": "Kathmandu", "start": 18.46, "end": 19.12},
    ]
    ass_text, count = build_ass_content(words, 1080, 1920, ratio="9:16", highlight=True)
    assert count == 5

    def _to_cs(ts: str) -> int:
        h, m, rest = ts.split(":")
        s, cs = rest.split(".")
        return ((int(h) * 3600 + int(m) * 60 + int(s)) * 100) + int(cs)

    intervals = []
    for line in ass_text.splitlines():
        if line.startswith("Dialogue:"):
            parts = line.split(",", 3)
            intervals.append((_to_cs(parts[1]), _to_cs(parts[2])))

    for (_, prev_end), (next_start, _) in zip(intervals, intervals[1:]):
        assert prev_end <= next_start

"""Stage 3: Sliding-window candidate shortlisting from heatmap, transcript, and audio RMS."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

from shorts_gen.app.config import Settings, load_settings
from shorts_gen.app.timing import stage_timer

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]

_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
_RMS_RE = re.compile(r"lavfi\.astats\.Overall\.RMS_level=([^\s]+)")
_SENTENCE_END_RE = re.compile(r"[.?!][\"')\]]*$")


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def extract_audio_rms_timeline(
    media_path: Path | str,
    cmd_runner: CommandRunner | None = None,
) -> list[tuple[float, float]]:
    """Extract 1-second RMS loudness (dBFS) samples via ffmpeg astats/ametadata."""
    runner = cmd_runner or _default_runner
    proc = runner(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(media_path),
            "-vn",
            "-af",
            "aresample=16000,asetnsamples=n=16000:p=0,astats=metadata=1:reset=1,"
            "ametadata=mode=print:key=lavfi.astats.Overall.RMS_level",
            "-f",
            "null",
            "-",
        ]
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg astats RMS extraction failed: {proc.stderr.strip()}")

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    timeline: list[tuple[float, float]] = []
    current_pts: float | None = None

    for line in combined.splitlines():
        pts_match = _PTS_RE.search(line)
        if pts_match:
            current_pts = float(pts_match.group(1))
            continue
        rms_match = _RMS_RE.search(line)
        if rms_match and current_pts is not None:
            raw_val = rms_match.group(1).strip().lower()
            if raw_val in ("-inf", "inf", "nan"):
                db = -90.0
            else:
                db = max(-90.0, min(0.0, float(raw_val)))
            timeline.append((current_pts, db))
            current_pts = None

    return timeline


def _flatten_words(transcript: dict[str, Any]) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for seg in transcript.get("segments") or []:
        for w in seg.get("words") or []:
            words.append(
                {
                    "text": str(w["text"]),
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                }
            )
    words.sort(key=lambda item: (item["start"], item["end"]))
    return words


def compute_heatmap_score(
    heatmap: list[dict[str, Any]] | None,
    start: float,
    end: float,
) -> float:
    """Compute time-weighted heatmap overlap in [0, 1] for window [start, end]."""
    if not heatmap or end <= start:
        return 0.0

    weighted_sum = 0.0
    covered = 0.0
    for bucket in heatmap:
        b_start = float(bucket.get("start_time", 0.0))
        b_end = float(bucket.get("end_time", 0.0))
        overlap = min(end, b_end) - max(start, b_start)
        if overlap > 0.0:
            val = max(0.0, min(1.0, float(bucket.get("value", 0.0))))
            weighted_sum += overlap * val
            covered += overlap

    if covered <= 0.0:
        return 0.0
    return max(0.0, min(1.0, weighted_sum / (end - start)))


def _window_audio_rms(
    rms_timeline: list[tuple[float, float]],
    start: float,
    end: float,
) -> float:
    """Return peak-aware RMS level (dBFS) within [start, end]."""
    if not rms_timeline:
        return -90.0
    samples = [db for ts, db in rms_timeline if start - 0.5 <= ts <= end + 0.5]
    if not samples:
        # Nearest sample fallback for very short sub-second clips.
        mid = (start + end) / 2.0
        nearest = min(rms_timeline, key=lambda item: abs(item[0] - mid))
        return nearest[1]
    mean_db = sum(samples) / len(samples)
    peak_db = max(samples)
    return 0.5 * mean_db + 0.5 * peak_db


def _window_completeness(
    words: list[dict[str, Any]],
    window_words: list[dict[str, Any]],
    start: float,
    end: float,
) -> float:
    """Score [0, 1] how cleanly [start, end] starts/ends on sentence boundaries."""
    if not window_words or not words:
        return 0.0

    first_word = window_words[0]
    last_word = window_words[-1]

    # Start score: 1.0 if window starts at beginning of transcript or right after sentence punctuation.
    first_idx = words.index(first_word)
    if first_idx == 0:
        start_score = 1.0
    else:
        prev_text = words[first_idx - 1]["text"].strip()
        start_score = 1.0 if _SENTENCE_END_RE.search(prev_text) else 0.25

    end_score = 1.0 if _SENTENCE_END_RE.search(last_word["text"].strip()) else 0.25
    # Slight penalty if window cuts far from words.
    edge_gap = abs(first_word["start"] - start) + abs(end - last_word["end"])
    gap_factor = max(0.5, 1.0 - min(edge_gap, 10.0) / 20.0)
    return round(0.5 * (start_score + end_score) * gap_factor, 4)


def generate_windows(
    duration: float,
    min_clip_sec: float = 15.0,
    max_clip_sec: float = 45.0,
    stride_sec: float = 5.0,
    window_lengths: tuple[float, ...] = (20.0, 30.0, 45.0),
) -> list[tuple[float, float]]:
    """Generate sliding candidate [start, end] windows across [0, duration]."""
    if duration <= 0.0:
        return []
    if duration <= min_clip_sec:
        return [(0.0, round(duration, 3))]

    lengths = sorted(
        {
            round(max(min_clip_sec, min(max_clip_sec, length)), 3)
            for length in window_lengths
            if length >= min_clip_sec
        }
    )
    if not lengths:
        lengths = [round(min_clip_sec, 3)]

    seen: set[tuple[float, float]] = set()
    windows: list[tuple[float, float]] = []

    for win_len in lengths:
        eff_len = min(win_len, duration)
        start = 0.0
        while start + eff_len <= duration + 1e-6:
            end = min(duration, start + eff_len)
            key = (round(start, 3), round(end, 3))
            if key not in seen and (key[1] - key[0]) >= min_clip_sec - 1e-6:
                seen.add(key)
                windows.append(key)
            if end >= duration - 1e-6:
                break
            start += stride_sec

        # Include tail-aligned window if the final stride didn't reach the end.
        tail_start = round(max(0.0, duration - eff_len), 3)
        tail_key = (tail_start, round(duration, 3))
        if tail_key not in seen and (tail_key[1] - tail_key[0]) >= min_clip_sec - 1e-6:
            seen.add(tail_key)
            windows.append(tail_key)

    windows.sort()
    return windows


def _minmax_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-9:
        return [0.5 if hi > 0.0 else 0.0 for _ in values]
    return [round((v - lo) / span, 4) for v in values]


def _iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0.0 else 0.0


def _select_diverse_top_k(
    scored_windows: list[dict[str, Any]],
    top_k: int,
    max_iou: float = 0.65,
) -> list[dict[str, Any]]:
    """Pick top_k candidates while avoiding near-duplicate overlapping sliding windows."""
    picked: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []

    for cand in scored_windows:
        if len(picked) >= top_k:
            break
        if any(_iou(cand["start"], cand["end"], p["start"], p["end"]) >= max_iou for p in picked):
            deferred.append(cand)
            continue
        picked.append(cand)

    if len(picked) < top_k:
        for cand in deferred:
            if len(picked) >= top_k:
                break
            picked.append(cand)

    return picked


def target_clip_count(duration: float, count: int | str | None) -> int:
    """Resolve N from explicit count or auto cap ceil(duration_min / 5)."""
    if count is None or (isinstance(count, str) and count.strip().lower() == "auto"):
        duration_min = max(1.0 / 60.0, duration / 60.0)
        return max(1, math.ceil(duration_min / 5.0))
    n = int(count)
    if n < 1:
        raise ValueError(f"Clip count must be >= 1, got {count}.")
    return n


def shortlist_candidates(
    manifest: dict[str, Any],
    transcript: dict[str, Any],
    count: int | str | None = None,
    settings: Settings | None = None,
    jobs_dir: Path | str | None = None,
    force: bool = False,
    cmd_runner: CommandRunner | None = None,
    rms_timeline_override: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Score sliding windows with zero-cost heuristics and return top 2*N candidates."""
    cfg = settings or load_settings()
    base_jobs = Path(jobs_dir) if jobs_dir is not None else cfg.jobs_dir
    video_id = str(manifest["video_id"])
    job_dir = base_jobs / video_id
    shortlist_path = job_dir / "shortlist.json"

    duration = float(transcript.get("duration") or manifest.get("duration") or 0.0)
    desired_n = target_clip_count(duration, count)
    top_k = max(2, 2 * desired_n)

    if not force and shortlist_path.exists():
        cached = json.loads(shortlist_path.read_text(encoding="utf-8"))
        all_windows = cached.get("all_windows") or []
        return {
            "video_id": video_id,
            "duration": cached["duration"],
            "has_heatmap": cached["has_heatmap"],
            "target_count": desired_n,
            "top_k": top_k,
            "candidates": _select_diverse_top_k(all_windows, top_k),
            "all_windows": all_windows,
        }

    job_dir.mkdir(parents=True, exist_ok=True)
    with stage_timer(video_id, "shortlist", jobs_dir=base_jobs, metadata={"top_k": top_k}):
        words = _flatten_words(transcript)
        heatmap = manifest.get("heatmap")
        has_heatmap = bool(heatmap)

        if rms_timeline_override is not None:
            rms_timeline = list(rms_timeline_override)
        else:
            audio_wav = job_dir / "audio_16k.wav"
            media_source = audio_wav if audio_wav.exists() else manifest.get("analysis_media_path")
            if media_source and Path(media_source).exists():
                rms_timeline = extract_audio_rms_timeline(media_source, cmd_runner=cmd_runner)
            else:
                rms_timeline = []

        windows = generate_windows(
            duration=duration,
            min_clip_sec=cfg.min_clip_sec,
            max_clip_sec=cfg.max_clip_sec,
            stride_sec=cfg.window_stride_sec,
        )

        raw_records: list[dict[str, Any]] = []
        for start, end in windows:
            win_words = [w for w in words if w["end"] >= start and w["start"] <= end]
            win_text = " ".join(w["text"] for w in win_words).strip()
            win_dur = max(0.1, end - start)
            speech_rate = len(win_words) / win_dur
            punct_count = win_text.count("?") + win_text.count("!")
            punct_density = punct_count / max(1, len(win_words))
            rms_db = _window_audio_rms(rms_timeline, start, end)
            heatmap_val = compute_heatmap_score(heatmap, start, end)
            completeness = _window_completeness(words, win_words, start, end)

            raw_records.append(
                {
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "duration": round(end - start, 3),
                    "text": win_text,
                    "word_count": len(win_words),
                    "heatmap": round(heatmap_val, 4),
                    "speech_rate": round(speech_rate, 4),
                    "punct_density": round(punct_density, 4),
                    "audio_rms_db": round(rms_db, 3),
                    "completeness": completeness,
                }
            )

        sr_norms = _minmax_normalize([r["speech_rate"] for r in raw_records])
        pd_norms = _minmax_normalize([r["punct_density"] for r in raw_records])
        rms_norms = _minmax_normalize([r["audio_rms_db"] for r in raw_records])

        for idx, rec in enumerate(raw_records):
            rec["speech_rate_norm"] = sr_norms[idx]
            rec["punct_norm"] = pd_norms[idx]
            rec["audio_norm"] = rms_norms[idx]

            if has_heatmap:
                score = (
                    0.40 * rec["heatmap"]
                    + 0.25 * rec["audio_norm"]
                    + 0.15 * rec["speech_rate_norm"]
                    + 0.10 * rec["punct_norm"]
                    + 0.10 * rec["completeness"]
                )
            else:
                score = (
                    0.40 * rec["audio_norm"]
                    + 0.25 * rec["speech_rate_norm"]
                    + 0.20 * rec["punct_norm"]
                    + 0.15 * rec["completeness"]
                )
            rec["heuristic_score"] = round(score, 4)

        raw_records.sort(key=lambda r: r["heuristic_score"], reverse=True)
        candidates = _select_diverse_top_k(raw_records, top_k)

        persisted = {
            "video_id": video_id,
            "duration": round(duration, 3),
            "has_heatmap": has_heatmap,
            "all_windows": raw_records,
        }
        _write_json(shortlist_path, persisted)

    return {
        "video_id": video_id,
        "duration": round(duration, 3),
        "has_heatmap": has_heatmap,
        "target_count": desired_n,
        "top_k": top_k,
        "candidates": candidates,
        "all_windows": raw_records,
    }

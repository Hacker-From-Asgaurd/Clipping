"""Stage 5: Non-maximum suppression, sentence-boundary snapping, and clip selection."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from shorts_gen.app.config import Settings, load_settings
from shorts_gen.app.timing import stage_timer

_SENTENCE_END_RE = re.compile(r"[.?!][\"')\]]*$")


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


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


def _sentence_boundaries(words: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    """Return sorted candidate sentence-start timestamps and sentence-end timestamps."""
    if not words:
        return [], []

    starts: list[float] = [words[0]["start"]]
    ends: list[float] = []

    for idx, word in enumerate(words):
        is_end = bool(_SENTENCE_END_RE.search(word["text"].strip()))
        next_gap = (words[idx + 1]["start"] - word["end"]) if idx + 1 < len(words) else 0.0
        if is_end or next_gap >= 0.8 or idx == len(words) - 1:
            ends.append(word["end"])
            if idx + 1 < len(words):
                starts.append(words[idx + 1]["start"])

    return sorted(set(starts)), sorted(set(ends))


def snap_and_clamp_boundaries(
    start: float,
    end: float,
    duration: float,
    words: list[dict[str, Any]],
    min_clip_sec: float = 15.0,
    max_clip_sec: float = 45.0,
    snap_tolerance_sec: float = 5.0,
) -> tuple[float, float]:
    """Snap [start, end] to nearest sentence boundaries and clamp length to [min, max]."""
    if duration <= 0.0:
        raise ValueError(f"Video duration must be > 0, got {duration}.")

    eff_min = min(min_clip_sec, duration)
    eff_max = min(max_clip_sec, duration)
    if eff_max < eff_min:
        eff_max = eff_min

    s = max(0.0, min(float(start), max(0.0, duration - eff_min)))
    e = max(s + eff_min, min(float(end), duration))

    sent_starts, sent_ends = _sentence_boundaries(words)

    # 1) Snap start to nearest sentence start within tolerance, leaving room for eff_min.
    valid_starts = [
        st for st in sent_starts
        if abs(st - s) <= snap_tolerance_sec and st <= duration - eff_min + 1e-6
    ]
    if valid_starts:
        s = min(valid_starts, key=lambda st: abs(st - s))

    # 2) Snap end to nearest sentence end that keeps length inside [eff_min, eff_max].
    min_end = s + eff_min
    max_end = min(duration, s + eff_max)
    valid_ends = [
        en for en in sent_ends
        if (min_end - 1e-6) <= en <= (max_end + 1e-6) and abs(en - e) <= snap_tolerance_sec
    ]
    if valid_ends:
        e = min(valid_ends, key=lambda en: abs(en - e))
    else:
        # Try shifting start slightly if a sentence end exists just outside [min_end, max_end].
        e = max(min_end, min(max_end, e))

    # 3) Final length & bounds clamp.
    s = max(0.0, min(s, duration - eff_min))
    e = max(s + eff_min, min(duration, s + eff_max, e))
    if (e - s) < eff_min - 1e-6:
        s = max(0.0, e - eff_min)
    if (e - s) > eff_max + 1e-6:
        e = s + eff_max

    return round(s, 3), round(e, 3)


def _has_sufficient_gap(
    cand_start: float,
    cand_end: float,
    selected: list[dict[str, Any]],
    min_gap_sec: float,
) -> bool:
    """Return True if [cand_start, cand_end] does not overlap and keeps >= min_gap_sec."""
    for item in selected:
        ex_start = float(item["start"])
        ex_end = float(item["end"])
        if not (cand_end + min_gap_sec <= ex_start + 1e-6 or cand_start >= ex_end + min_gap_sec - 1e-6):
            return False
    return True


def select_clips(
    scores_result: dict[str, Any],
    transcript: dict[str, Any],
    count: int | str | None = "auto",
    settings: Settings | None = None,
    jobs_dir: Path | str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Select final non-overlapping clips via top-N / auto threshold, NMS, and snapping."""
    cfg = settings or load_settings()
    base_jobs = Path(jobs_dir) if jobs_dir is not None else cfg.jobs_dir
    video_id = str(scores_result["video_id"])
    job_dir = base_jobs / video_id
    selected_path = job_dir / "selected.json"

    normalized_count: int | str = (
        "auto"
        if count is None or (isinstance(count, str) and count.strip().lower() == "auto")
        else int(count)
    )
    if isinstance(normalized_count, int) and normalized_count < 1:
        raise ValueError(f"Clip count must be >= 1 or 'auto', got {count}.")

    if not force and selected_path.exists():
        cached = json.loads(selected_path.read_text(encoding="utf-8"))
        if cached.get("requested_count") == normalized_count and (
            normalized_count != "auto" or cached.get("selected_count", 0) > 0
        ):
            return cached

    duration = float(transcript.get("duration") or scores_result.get("duration") or 0.0)
    words = _flatten_words(transcript)
    raw_clips = list(scores_result.get("clips") or [])

    job_dir.mkdir(parents=True, exist_ok=True)
    with stage_timer(video_id, "select", jobs_dir=base_jobs, metadata={"count": normalized_count}):
        # Snap and clamp all candidate boundaries before NMS so gap checks reflect final timings.
        snapped_candidates: list[dict[str, Any]] = []
        for clip in raw_clips:
            new_start, new_end = snap_and_clamp_boundaries(
                start=float(clip["start"]),
                end=float(clip["end"]),
                duration=duration,
                words=words,
                min_clip_sec=cfg.min_clip_sec,
                max_clip_sec=cfg.max_clip_sec,
            )
            snapped_candidates.append(
                {
                    **clip,
                    "start": new_start,
                    "end": new_end,
                    "duration": round(new_end - new_start, 3),
                }
            )

        snapped_candidates.sort(key=lambda c: float(c["score"]), reverse=True)

        low_confidence = False
        if normalized_count == "auto":
            duration_min = max(1.0 / 60.0, duration / 60.0)
            max_clips = max(1, math.ceil(duration_min / 5.0))
            eligible = [
                c for c in snapped_candidates if float(c["score"]) >= cfg.auto_score_threshold
            ]
            if not eligible and snapped_candidates:
                # Never return 0 clips in auto mode when candidates exist: return top 1-3 fallback clips.
                low_confidence = True
                max_clips = min(3, max(1, max_clips))
                eligible = snapped_candidates
        else:
            max_clips = int(normalized_count)
            eligible = snapped_candidates

        chosen: list[dict[str, Any]] = []
        for cand in eligible:
            if len(chosen) >= max_clips:
                break
            if _has_sufficient_gap(cand["start"], cand["end"], chosen, cfg.min_gap_sec):
                chosen.append({**cand, "low_confidence": low_confidence})

        # Assign 1-based rank by score, then sort chronologically or keep rank metadata.
        for idx, item in enumerate(chosen, start=1):
            item["rank"] = idx

        payload = {
            "video_id": video_id,
            "duration": round(duration, 3),
            "requested_count": normalized_count,
            "min_gap_sec": cfg.min_gap_sec,
            "auto_score_threshold": cfg.auto_score_threshold,
            "low_confidence": low_confidence,
            "selected_count": len(chosen),
            "clips": chosen,
        }
        _write_json(selected_path, payload)

    return payload

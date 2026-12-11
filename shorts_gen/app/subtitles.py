"""Stage 7: ASS subtitle generation with 2-line max, per-ratio safe margins, and active-word highlight."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from shorts_gen.app.config import ASPECT_RATIO_FACTORS, Settings, load_settings
from shorts_gen.app.timing import stage_timer

# Margin ratios (left_pct, right_pct, bottom_pct) of PlayResX / PlayResY.
SAFE_MARGIN_RATIOS: dict[str, tuple[float, float, float]] = {
    "9:16": (0.08, 0.12, 0.18),
    "4:5": (0.07, 0.07, 0.10),
    "1:1": (0.07, 0.07, 0.09),
    "16:9": (0.08, 0.08, 0.07),
}

MAX_CHARS_PER_LINE: dict[str, int] = {
    "9:16": 22,
    "4:5": 28,
    "1:1": 28,
    "16:9": 38,
}

_SENTENCE_END_RE = re.compile(r"[.?!][\"')\]]*$")


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds as ASS H:MM:SS.cc (centiseconds)."""
    clamped = max(0.0, float(seconds))
    total_cs = int(round(clamped * 100))
    cs = total_cs % 100
    total_sec = total_cs // 100
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours}:{minutes:02d}:{sec:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escape characters that have special meaning in ASS dialogue lines."""
    return (
        text.replace("\\", "\\\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", " ")
        .strip()
    )


def ffmpeg_ass_filter_arg(ass_path: Path | str) -> str:
    """Format an ASS file path safely for ffmpeg's ass='...' filter on Windows/POSIX."""
    posix = Path(ass_path).resolve().as_posix()
    # Escape drive colon (e.g. C:/...) and single quotes for ffmpeg filter option parsing.
    escaped = posix.replace(":", r"\:").replace("'", r"\'")
    return f"ass='{escaped}'"


def extract_clip_words(
    transcript: dict[str, Any],
    clip_start: float,
    clip_end: float,
) -> list[dict[str, Any]]:
    """Extract words overlapping [clip_start, clip_end] shifted to clip-relative timestamps."""
    clip_dur = max(0.05, clip_end - clip_start)
    rel_words: list[dict[str, Any]] = []

    for seg in transcript.get("segments") or []:
        for w in seg.get("words") or []:
            ws = float(w["start"])
            we = float(w["end"])
            if we <= clip_start or ws >= clip_end:
                continue
            rs = max(0.0, ws - clip_start)
            re_ = min(clip_dur, we - clip_start)
            if re_ <= rs:
                re_ = min(clip_dur, rs + 0.05)
            text = str(w["text"]).strip()
            if text and re_ > rs:
                rel_words.append({"text": text, "start": round(rs, 3), "end": round(re_, 3)})

    rel_words.sort(key=lambda item: (item["start"], item["end"]))
    return rel_words


def _wrap_two_lines(words: list[dict[str, Any]], max_chars_per_line: int) -> list[list[int]]:
    """Split word indices of one cue into 1 or at most 2 balanced lines."""
    if not words:
        return []
    full_len = sum(len(w["text"]) for w in words) + max(0, len(words) - 1)
    if full_len <= max_chars_per_line or len(words) == 1:
        return [list(range(len(words)))]

    # Split near the character midpoint so both lines look balanced.
    best_split = 1
    best_diff = float("inf")
    for idx in range(1, len(words)):
        line1 = " ".join(w["text"] for w in words[:idx])
        line2 = " ".join(w["text"] for w in words[idx:])
        diff = abs(len(line1) - len(line2))
        if max(len(line1), len(line2)) <= max_chars_per_line + 4 and diff < best_diff:
            best_diff = diff
            best_split = idx
        elif best_diff == float("inf") and diff < best_diff:
            best_diff = diff
            best_split = idx

    return [list(range(0, best_split)), list(range(best_split, len(words)))]


def group_words_into_cues(
    words: list[dict[str, Any]],
    ratio: str = "9:16",
    max_lines: int = 2,
    max_words_per_cue: int = 8,
    pause_threshold_sec: float = 0.45,
) -> list[dict[str, Any]]:
    """Group relative-timed words into cues guaranteed to fit within max_lines (2 lines max)."""
    if max_lines != 2:
        raise ValueError("Subtitles support max_lines=2.")
    max_chars_line = MAX_CHARS_PER_LINE.get(ratio, 24)
    max_cue_chars = max_chars_line * max_lines

    cues: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []

    def _flush() -> None:
        if not buf:
            return
        line_indices = _wrap_two_lines(buf, max_chars_line)
        cues.append(
            {
                "start": buf[0]["start"],
                "end": buf[-1]["end"],
                "words": list(buf),
                "lines": line_indices,
            }
        )
        buf.clear()

    for word in words:
        if buf:
            gap = word["start"] - buf[-1]["end"]
            candidate = buf + [word]
            cand_chars = sum(len(w["text"]) for w in candidate) + max(0, len(candidate) - 1)
            prev_ended_sentence = bool(_SENTENCE_END_RE.search(buf[-1]["text"]))
            if (
                gap >= pause_threshold_sec
                or prev_ended_sentence
                or len(candidate) > max_words_per_cue
                or cand_chars > max_cue_chars
            ):
                _flush()
        buf.append(word)

    _flush()
    return cues


def build_ass_content(
    words: list[dict[str, Any]],
    out_w: int,
    out_h: int,
    ratio: str = "9:16",
    highlight: bool = True,
) -> tuple[str, int]:
    """Generate full ASS subtitle file text and return (ass_text, dialogue_event_count)."""
    if ratio not in ASPECT_RATIO_FACTORS:
        raise ValueError(f"Unsupported ratio '{ratio}'.")

    left_pct, right_pct, bottom_pct = SAFE_MARGIN_RATIOS[ratio]
    margin_l = max(16, int(round(out_w * left_pct)))
    margin_r = max(16, int(round(out_w * right_pct)))
    margin_v = max(24, int(round(out_h * bottom_pct)))
    font_size = max(28, int(round(min(out_w, out_h) * 0.062)))
    outline = max(2, int(round(font_size * 0.06)))

    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {out_w}",
            f"PlayResY: {out_h}",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Default,Arial,{font_size},&H00FFFFFF,&H0000D7FF,&H00000000,&H64000000,"
            f"-1,0,0,0,100,100,0,0,1,{outline},1,2,{margin_l},{margin_r},{margin_v},1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    cues = group_words_into_cues(words, ratio=ratio, max_lines=2)
    raw_events: list[tuple[float, float, str]] = []

    for cue_idx, cue in enumerate(cues):
        cue_words = cue["words"]
        lines = cue["lines"]
        next_cue_start = cues[cue_idx + 1]["start"] if cue_idx + 1 < len(cues) else None

        if not highlight:
            line_strs = [
                " ".join(escape_ass_text(cue_words[i]["text"]) for i in line_idxs)
                for line_idxs in lines
            ]
            end_ts = cue["end"]
            if next_cue_start is not None:
                end_ts = min(end_ts, next_cue_start)
            end_ts = max(cue["start"] + 0.02, end_ts)
            raw_events.append((cue["start"], end_ts, "\\N".join(line_strs)))
            continue

        # Active-word highlight: emit strictly non-overlapping events per word inside the 2-line cue.
        for active_idx, active_word in enumerate(cue_words):
            ev_start = active_word["start"]
            if active_idx + 1 < len(cue_words):
                ev_end = max(ev_start + 0.02, cue_words[active_idx + 1]["start"])
            else:
                ev_end = max(ev_start + 0.02, cue["end"])
                if next_cue_start is not None:
                    ev_end = min(ev_end, max(ev_start + 0.02, next_cue_start))

            rendered_lines: list[str] = []
            for line_idxs in lines:
                tokens: list[str] = []
                for idx in line_idxs:
                    w_txt = escape_ass_text(cue_words[idx]["text"])
                    if idx == active_idx:
                        tokens.append(r"{\c&H0000D7FF&\fscx108\fscy108}" + w_txt + r"{\c&H00FFFFFF&\fscx100\fscy100}")
                    else:
                        tokens.append(w_txt)
                rendered_lines.append(" ".join(tokens))

            raw_events.append((ev_start, ev_end, "\\N".join(rendered_lines)))

    # Quantize to centiseconds and enforce strictly non-overlapping intervals so libass never stacks 2 lines.
    events: list[str] = []
    prev_end_cs = 0
    for idx, (s_sec, e_sec, body) in enumerate(raw_events):
        s_cs = max(prev_end_cs, int(round(max(0.0, s_sec) * 100)))
        raw_e_cs = int(round(max(0.0, e_sec) * 100))
        if idx + 1 < len(raw_events):
            next_raw_s_cs = int(round(max(0.0, raw_events[idx + 1][0]) * 100))
            if next_raw_s_cs > s_cs:
                raw_e_cs = min(raw_e_cs, next_raw_s_cs)
        e_cs = max(s_cs + 1, raw_e_cs)
        prev_end_cs = e_cs
        events.append(
            f"Dialogue: 0,{format_ass_timestamp(s_cs / 100.0)},{format_ass_timestamp(e_cs / 100.0)},"
            f"Default,,0,0,0,,{body}"
        )

    return header + "\n" + "\n".join(events) + ("\n" if events else ""), len(events)


def generate_subtitles(
    transcript: dict[str, Any],
    clip_start: float,
    clip_end: float,
    ratio: str = "9:16",
    video_id: str | None = None,
    clip_index: int = 1,
    highlight: bool = True,
    settings: Settings | None = None,
    jobs_dir: Path | str | None = None,
    out_path: Path | str | None = None,
    force: bool = False,
    out_dimensions: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build and persist an ASS subtitle file for a single clip."""
    cfg = settings or load_settings()
    base_jobs = Path(jobs_dir) if jobs_dir is not None else cfg.jobs_dir
    if ratio.strip().lower() == "original":
        out_w, out_h = out_dimensions or cfg.target_dimensions("16:9")
        if out_h > out_w:
            layout_ratio = "9:16"
        elif abs(out_w - out_h) <= 16:
            layout_ratio = "1:1"
        else:
            layout_ratio = "16:9"
    else:
        layout_ratio = ratio
        out_w, out_h = out_dimensions or cfg.target_dimensions(ratio)

    ratio_tag = ratio.replace(":", "x")
    if out_path is not None:
        ass_path = Path(out_path)
    elif video_id:
        ass_path = base_jobs / video_id / "subtitles" / f"clip_{clip_index}_{ratio_tag}.ass"
    else:
        ass_path = base_jobs / f"clip_{clip_index}_{ratio_tag}.ass"

    words = extract_clip_words(transcript, clip_start=clip_start, clip_end=clip_end)

    def _run() -> dict[str, Any]:
        if not force and ass_path.exists() and ass_path.stat().st_size > 0:
            text = ass_path.read_text(encoding="utf-8")
            event_count = sum(1 for line in text.splitlines() if line.startswith("Dialogue:"))
            return {
                "ass_path": str(ass_path.resolve()),
                "ffmpeg_filter": ffmpeg_ass_filter_arg(ass_path),
                "ratio": ratio,
                "out_width": out_w,
                "out_height": out_h,
                "highlight": highlight,
                "word_count": len(words),
                "event_count": event_count,
            }

        ass_text, event_count = build_ass_content(
            words=words,
            out_w=out_w,
            out_h=out_h,
            ratio=layout_ratio,
            highlight=highlight,
        )
        ass_path.parent.mkdir(parents=True, exist_ok=True)
        ass_path.write_text(ass_text, encoding="utf-8")
        return {
            "ass_path": str(ass_path.resolve()),
            "ffmpeg_filter": ffmpeg_ass_filter_arg(ass_path),
            "ratio": ratio,
            "out_width": out_w,
            "out_height": out_h,
            "highlight": highlight,
            "word_count": len(words),
            "event_count": event_count,
        }

    if video_id:
        with stage_timer(
            video_id,
            f"subtitles_clip{clip_index}",
            jobs_dir=base_jobs,
            metadata={"ratio": ratio, "highlight": highlight},
        ):
            return _run()
    return _run()

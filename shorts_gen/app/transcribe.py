"""Stage 2: Transcription with 3-path fallback (captions json3 -> hosted ASR -> faster-whisper)."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np
from pydantic import BaseModel, Field

from shorts_gen.app.cancel import CancelToken
from shorts_gen.app.config import Settings, load_settings
from shorts_gen.app.ingest import YOUTUBE_BOT_BLOCK_MSG, is_youtube_bot_block, ytdlp_cookie_args
from shorts_gen.app.timing import stage_timer

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


class WordTiming(BaseModel):
    """Single transcribed word with start/end timestamps in seconds."""

    text: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class TranscriptSegment(BaseModel):
    """Transcript segment containing word-level timings."""

    id: int = Field(ge=0)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: list[WordTiming]


class TranscriptDocument(BaseModel):
    """Canonical transcript JSON schema shared by all ASR paths."""

    video_id: str
    backend: str
    language: str
    duration: float = Field(ge=0.0)
    segments: list[TranscriptSegment]


class CaptionsUnavailableError(RuntimeError):
    """Raised when YouTube captions are absent or lack word-level timing."""


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def validate_transcript(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a transcript payload against the canonical schema."""
    return TranscriptDocument.model_validate(payload).model_dump()


def extract_audio_wav(
    media_path: Path | str,
    job_dir: Path,
    force: bool = False,
    cmd_runner: CommandRunner | None = None,
) -> Path:
    """Extract 16 kHz mono 16-bit PCM WAV audio for ASR and audio energy analysis."""
    wav_path = job_dir / "audio_16k.wav"
    if not force and wav_path.exists() and wav_path.stat().st_size > 0:
        return wav_path

    runner = cmd_runner or _default_runner
    proc = runner(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {proc.stderr.strip()}")
    if not wav_path.exists():
        raise FileNotFoundError(f"Expected extracted audio at {wav_path}")
    return wav_path


def _compress_audio_for_upload(
    wav_path: Path,
    job_dir: Path,
    cmd_runner: CommandRunner | None = None,
) -> Path:
    """Create a compact 16 kHz mono MP3 when WAV exceeds hosted ASR size limits."""
    if wav_path.stat().st_size <= 20 * 1024 * 1024:
        return wav_path
    mp3_path = job_dir / "audio_16k.mp3"
    if mp3_path.exists() and mp3_path.stat().st_size > 0:
        return mp3_path
    runner = cmd_runner or _default_runner
    proc = runner(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(wav_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "48k",
            str(mp3_path),
        ]
    )
    if proc.returncode != 0 or not mp3_path.exists():
        raise RuntimeError(f"ffmpeg mp3 compression failed: {proc.stderr.strip()}")
    return mp3_path


def parse_json3_captions(
    json3_data: dict[str, Any],
    video_id: str,
    language: str = "en",
    duration: float = 0.0,
) -> dict[str, Any]:
    """Parse YouTube json3 captions into the canonical schema only if word timings exist."""
    events = json3_data.get("events") or []
    segments: list[dict[str, Any]] = []
    timed_offset_words = 0
    total_words = 0

    for event in events:
        raw_segs = event.get("segs")
        if not raw_segs or "tStartMs" not in event:
            continue

        base_ms = int(event["tStartMs"])
        dur_ms = int(event.get("dDurationMs") or 0)
        event_end = (base_ms + dur_ms) / 1000.0 if dur_ms > 0 else None

        raw_tokens: list[tuple[str, float, bool]] = []
        for seg in raw_segs:
            text = str(seg.get("utf8") or "").replace("\n", " ").strip()
            if not text:
                continue
            has_offset = "tOffsetMs" in seg
            offset_ms = int(seg.get("tOffsetMs") or 0)
            start_sec = max(0.0, (base_ms + offset_ms) / 1000.0)
            # Only true word-level timing has one word per timed seg (or explicit offset tokens).
            pieces = text.split()
            if len(pieces) > 1:
                # Multiple words share a single timestamp -> not word-level timing.
                raise CaptionsUnavailableError(
                    "json3 caption segment contains multiple words without per-word offsets."
                )
            raw_tokens.append((pieces[0], start_sec, has_offset))
            total_words += 1
            if has_offset:
                timed_offset_words += 1

        if not raw_tokens:
            continue

        words: list[dict[str, Any]] = []
        for idx, (word_text, w_start, _) in enumerate(raw_tokens):
            if idx + 1 < len(raw_tokens):
                next_start = raw_tokens[idx + 1][1]
                w_end = max(w_start + 0.02, next_start)
            elif event_end is not None and event_end > w_start:
                w_end = event_end
            else:
                w_end = w_start + 0.35
            words.append({"text": word_text, "start": round(w_start, 3), "end": round(w_end, 3)})

        seg_start = words[0]["start"]
        seg_end = max(words[-1]["end"], seg_start + 0.02)
        segments.append(
            {
                "id": len(segments),
                "start": round(seg_start, 3),
                "end": round(seg_end, 3),
                "text": " ".join(w["text"] for w in words),
                "words": words,
            }
        )

    if total_words < 2 or timed_offset_words == 0 or not segments:
        raise CaptionsUnavailableError("Captions do not contain word-level timing offsets.")

    inferred_duration = max(duration, segments[-1]["end"])
    return validate_transcript(
        {
            "video_id": video_id,
            "backend": "captions",
            "language": language,
            "duration": round(float(inferred_duration), 3),
            "segments": segments,
        }
    )


def transcribe_from_captions_json3(
    manifest: dict[str, Any],
    job_dir: Path,
    languages: tuple[str, ...] = ("en", "en-US", "en-GB"),
    cmd_runner: CommandRunner | None = None,
) -> dict[str, Any]:
    """Attempt to download and parse YouTube json3 word-timed captions."""
    if manifest.get("source_type") != "url" or not manifest.get("source_ref"):
        raise CaptionsUnavailableError("Captions are only supported for URL sources.")

    video_id = str(manifest["video_id"])
    existing = sorted(job_dir.glob("captions*.json3"))
    if not existing:
        runner = cmd_runner or _default_runner
        proc = runner(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--write-subs",
                "--write-auto-subs",
                "--sub-format",
                "json3",
                "--sub-langs",
                ",".join(languages),
                "--skip-download",
                "--no-playlist",
                "--no-warnings",
                *ytdlp_cookie_args(),
                "-o",
                str(job_dir / "captions"),
                str(manifest["source_ref"]),
            ]
        )
        if proc.returncode != 0:
            if is_youtube_bot_block(proc.stderr):
                raise CaptionsUnavailableError(YOUTUBE_BOT_BLOCK_MSG)
            raise CaptionsUnavailableError(f"yt-dlp subtitle fetch failed: {proc.stderr.strip()}")
        existing = sorted(job_dir.glob("captions*.json3"))

    if not existing:
        raise CaptionsUnavailableError("No json3 caption tracks found.")

    last_err: Exception | None = None
    for track_path in existing:
        try:
            raw = json.loads(track_path.read_text(encoding="utf-8"))
            lang_parts = track_path.stem.split(".")
            lang = lang_parts[-1] if len(lang_parts) > 1 else "en"
            return parse_json3_captions(
                raw,
                video_id=video_id,
                language=lang,
                duration=float(manifest.get("duration") or 0.0),
            )
        except Exception as exc:
            last_err = exc

    raise CaptionsUnavailableError(f"No json3 track had valid word timings: {last_err}")


def _map_words_to_segments(
    raw_segments: list[dict[str, Any]],
    raw_words: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert hosted ASR segments + flat word list into canonical nested segments."""
    parsed_words: list[dict[str, Any]] = []
    for item in raw_words:
        text = str(item.get("word") or item.get("text") or "").strip()
        if not text:
            continue
        start = round(float(item["start"]), 3)
        end = round(max(start + 0.01, float(item["end"])), 3)
        parsed_words.append({"text": text, "start": start, "end": end})

    if not raw_segments and parsed_words:
        return [
            {
                "id": 0,
                "start": parsed_words[0]["start"],
                "end": parsed_words[-1]["end"],
                "text": " ".join(w["text"] for w in parsed_words),
                "words": parsed_words,
            }
        ]

    segments: list[dict[str, Any]] = []
    word_idx = 0
    for seg in raw_segments:
        s_start = round(float(seg["start"]), 3)
        s_end = round(max(s_start + 0.01, float(seg["end"])), 3)
        seg_words: list[dict[str, Any]] = []

        if isinstance(seg.get("words"), list) and seg["words"]:
            for w in seg["words"]:
                w_text = str(w.get("word") or w.get("text") or "").strip()
                if not w_text:
                    continue
                ws = round(float(w["start"]), 3)
                we = round(max(ws + 0.01, float(w["end"])), 3)
                seg_words.append({"text": w_text, "start": ws, "end": we})
        else:
            while word_idx < len(parsed_words):
                w = parsed_words[word_idx]
                mid = (w["start"] + w["end"]) / 2.0
                if mid <= s_end + 0.05:
                    if mid >= s_start - 0.05 or not seg_words:
                        seg_words.append(w)
                    word_idx += 1
                else:
                    break

        text = str(seg.get("text") or "").strip() or " ".join(w["text"] for w in seg_words)
        if not seg_words and text:
            # Synthesize single-word fallback only if segment text is one token.
            tokens = text.split()
            span = max(0.02, s_end - s_start)
            step = span / max(1, len(tokens))
            seg_words = [
                {
                    "text": tok,
                    "start": round(s_start + i * step, 3),
                    "end": round(s_start + (i + 1) * step, 3),
                }
                for i, tok in enumerate(tokens)
            ]

        segments.append(
            {
                "id": len(segments),
                "start": s_start,
                "end": s_end,
                "text": text,
                "words": seg_words,
            }
        )
    return segments


def transcribe_hosted_asr(
    audio_path: Path,
    video_id: str,
    duration: float = 0.0,
    job_dir: Path | None = None,
    http_client: httpx.Client | None = None,
    cmd_runner: CommandRunner | None = None,
) -> dict[str, Any]:
    """Transcribe audio via an OpenAI/Groq-compatible Whisper verbose_json endpoint."""
    api_key = os.getenv("HOSTED_ASR_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing HOSTED_ASR_API_KEY / GROQ_API_KEY for hosted ASR.")

    endpoint = os.getenv(
        "HOSTED_ASR_URL",
        "https://api.groq.com/openai/v1/audio/transcriptions",
    )
    model = os.getenv("HOSTED_ASR_MODEL", "whisper-large-v3-turbo")

    upload_file = (
        _compress_audio_for_upload(audio_path, job_dir or audio_path.parent, cmd_runner=cmd_runner)
        if audio_path.exists()
        else audio_path
    )

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=180.0)
    try:
        with upload_file.open("rb") as fh:
            resp = client.post(
                endpoint,
                headers={"Authorization": f"Bearer {api_key}"},
                data={
                    "model": model,
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": ["word", "segment"],
                },
                files={"file": (upload_file.name, fh, "application/octet-stream")},
            )
        resp.raise_for_status()
        payload = resp.json()
    finally:
        if own_client:
            client.close()

    segments = _map_words_to_segments(payload.get("segments") or [], payload.get("words") or [])
    final_duration = float(payload.get("duration") or duration or (segments[-1]["end"] if segments else 0.0))
    return validate_transcript(
        {
            "video_id": video_id,
            "backend": "hosted_asr",
            "language": str(payload.get("language") or "en"),
            "duration": round(final_duration, 3),
            "segments": segments,
        }
    )


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_audio_input_for_whisper(audio_path: Path) -> np.ndarray | str:
    """Decode 16 kHz mono 16-bit PCM WAV via stdlib wave to avoid PyAV metadata_errors mismatches."""
    try:
        with wave.open(str(audio_path), "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                raw = wf.readframes(wf.getnframes())
                return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        pass
    return str(audio_path)


def transcribe_faster_whisper(
    audio_path: Path,
    video_id: str,
    settings: Settings,
    duration: float = 0.0,
    model_factory: Callable[..., Any] | None = None,
    cancel_token: CancelToken | None = None,
) -> dict[str, Any]:
    """Transcribe audio locally using faster-whisper with word_timestamps=True."""
    if cancel_token is not None:
        cancel_token.check()
    if model_factory is None:
        from faster_whisper import WhisperModel

        model_factory = WhisperModel

    model = model_factory(
        settings.whisper_model,
        device=settings.device,
        compute_type=settings.whisper_compute_type,
    )
    try:
        audio_input = _load_audio_input_for_whisper(audio_path)
        seg_iter, info = model.transcribe(
            audio_input,
            language=None,  # Auto-detect spoken language (e.g. Hindi/Hinglish/English)
            word_timestamps=True,
            vad_filter=True,
        )
        segments: list[dict[str, Any]] = []
        for seg in seg_iter:
            if cancel_token is not None:
                cancel_token.check()
            words: list[dict[str, Any]] = []
            for w in getattr(seg, "words", None) or []:
                w_text = str(w.word).strip()
                if not w_text:
                    continue
                ws = round(max(0.0, float(w.start)), 3)
                we = round(max(ws + 0.01, float(w.end)), 3)
                words.append({"text": w_text, "start": ws, "end": we})

            s_start = round(max(0.0, float(seg.start)), 3)
            s_end = round(max(s_start + 0.01, float(seg.end)), 3)
            segments.append(
                {
                    "id": len(segments),
                    "start": s_start,
                    "end": s_end,
                    "text": str(seg.text).strip(),
                    "words": words,
                }
            )
        language = str(getattr(info, "language", None) or "en")
        info_dur = float(getattr(info, "duration", 0.0) or duration or (segments[-1]["end"] if segments else 0.0))
    finally:
        del model
        _clear_cuda_cache()

    return validate_transcript(
        {
            "video_id": video_id,
            "backend": "faster_whisper",
            "language": language,
            "duration": round(info_dur, 3),
            "segments": segments,
        }
    )


def transcribe_video(
    manifest: dict[str, Any],
    settings: Settings | None = None,
    jobs_dir: Path | str | None = None,
    force: bool = False,
    cmd_runner: CommandRunner | None = None,
    http_client: httpx.Client | None = None,
    model_factory: Callable[..., Any] | None = None,
    cancel_token: CancelToken | None = None,
) -> dict[str, Any]:
    """Run Stage 2 transcription using configured backend and automatic fallback."""
    cfg = settings or load_settings()
    base_jobs = Path(jobs_dir) if jobs_dir is not None else cfg.jobs_dir
    video_id = str(manifest["video_id"])
    job_dir = base_jobs / video_id
    transcript_path = job_dir / "transcript.json"

    if not force and transcript_path.exists():
        return validate_transcript(json.loads(transcript_path.read_text(encoding="utf-8")))

    job_dir.mkdir(parents=True, exist_ok=True)
    duration = float(manifest.get("duration") or 0.0)

    order = {
        "captions": ("captions", "hosted_asr", "faster_whisper"),
        "hosted_asr": ("hosted_asr", "faster_whisper"),
        "faster_whisper": ("faster_whisper",),
    }.get(cfg.asr_backend)
    if order is None:
        raise ValueError(f"Unsupported ASR_BACKEND '{cfg.asr_backend}'.")

    with stage_timer(video_id, "transcribe", jobs_dir=base_jobs, metadata={"asr_backend": cfg.asr_backend}):
        wav_path: Path | None = None
        errors: list[str] = []

        for backend in order:
            try:
                if backend == "captions":
                    result = transcribe_from_captions_json3(
                        manifest,
                        job_dir=job_dir,
                        cmd_runner=cmd_runner,
                    )
                else:
                    if wav_path is None:
                        media_path = manifest.get("analysis_media_path")
                        if not media_path:
                            raise FileNotFoundError("manifest missing analysis_media_path")
                        wav_path = extract_audio_wav(
                            media_path,
                            job_dir=job_dir,
                            force=force,
                            cmd_runner=cmd_runner,
                        )
                    if backend == "hosted_asr":
                        result = transcribe_hosted_asr(
                            wav_path,
                            video_id=video_id,
                            duration=duration,
                            job_dir=job_dir,
                            http_client=http_client,
                            cmd_runner=cmd_runner,
                        )
                    else:
                        result = transcribe_faster_whisper(
                            wav_path,
                            video_id=video_id,
                            settings=cfg,
                            duration=duration,
                            model_factory=model_factory,
                            cancel_token=cancel_token,
                        )
                _write_json(transcript_path, result)
                return result
            except Exception as exc:
                if cancel_token is not None and cancel_token.is_cancelled():
                    raise
                errors.append(f"{backend}: {type(exc).__name__}: {exc}")

        raise RuntimeError("All transcription backends failed: " + " | ".join(errors))

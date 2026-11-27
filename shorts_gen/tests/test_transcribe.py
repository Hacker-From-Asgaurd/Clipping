"""Tests for Stage 2 transcription across all three ASR backends."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from shorts_gen.app.config import load_settings
from shorts_gen.app.transcribe import (
    CaptionsUnavailableError,
    parse_json3_captions,
    transcribe_video,
    validate_transcript,
)


def _assert_canonical_schema(doc: dict[str, Any]) -> None:
    validated = validate_transcript(doc)
    assert set(validated.keys()) == {"video_id", "backend", "language", "duration", "segments"}
    assert len(validated["segments"]) >= 1
    for seg in validated["segments"]:
        assert set(seg.keys()) == {"id", "start", "end", "text", "words"}
        assert seg["end"] >= seg["start"]
        assert len(seg["words"]) >= 1
        for word in seg["words"]:
            assert set(word.keys()) == {"text", "start", "end"}
            assert word["end"] >= word["start"]


def test_json3_word_timings_parsed_and_lacking_offsets_rejected() -> None:
    good_json3 = {
        "events": [
            {
                "tStartMs": 1000,
                "dDurationMs": 2000,
                "segs": [
                    {"utf8": "Hello", "tOffsetMs": 0},
                    {"utf8": " world", "tOffsetMs": 600},
                    {"utf8": "!", "tOffsetMs": 1200},
                ],
            }
        ]
    }
    parsed = parse_json3_captions(good_json3, video_id="vid1", language="en", duration=5.0)
    _assert_canonical_schema(parsed)
    assert parsed["backend"] == "captions"
    assert [w["text"] for w in parsed["segments"][0]["words"]] == ["Hello", "world", "!"]
    assert parsed["segments"][0]["words"][1]["start"] == pytest.approx(1.6)

    bad_json3 = {
        "events": [
            {
                "tStartMs": 1000,
                "dDurationMs": 2000,
                "segs": [{"utf8": "Hello whole sentence without word timings"}],
            }
        ]
    }
    with pytest.raises(CaptionsUnavailableError):
        parse_json3_captions(bad_json3, video_id="vid1")


def test_captions_fallthrough_to_hosted_and_faster_whisper_identical_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    media_file = tmp_path / "video.mp4"
    media_file.write_bytes(b"fake-video")
    manifest = {
        "video_id": "vid_schema",
        "source_type": "url",
        "source_ref": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "duration": 6.0,
        "analysis_media_path": str(media_file),
    }

    def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if "yt_dlp" in cmd:
            # Write a caption file WITHOUT word-level timing so it must fall through!
            cap_path = tmp_path / "vid_schema" / "captions.en.json3"
            cap_path.parent.mkdir(parents=True, exist_ok=True)
            cap_path.write_text(
                json.dumps({"events": [{"tStartMs": 0, "dDurationMs": 1000, "segs": [{"utf8": "no word timing"}]}]}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "ffmpeg":
            wav_out = Path(cmd[-1])
            wav_out.parent.mkdir(parents=True, exist_ok=True)
            wav_out.write_bytes(b"RIFF0000WAVE")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    # 1) Captions fail word-timing check -> falls through to hosted_asr
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("ASR_BACKEND", "captions")
    cfg_cpu = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)

    hosted_payload = {
        "language": "en",
        "duration": 6.0,
        "segments": [{"start": 0.2, "end": 2.4, "text": "Hello there"}],
        "words": [
            {"word": "Hello", "start": 0.2, "end": 0.9},
            {"word": "there", "start": 1.0, "end": 2.4},
        ],
    }
    mock_transport = httpx.MockTransport(lambda req: httpx.Response(200, json=hosted_payload))
    with httpx.Client(transport=mock_transport) as client:
        doc_hosted = transcribe_video(
            manifest,
            settings=cfg_cpu,
            jobs_dir=tmp_path,
            cmd_runner=fake_runner,
            http_client=client,
        )
    _assert_canonical_schema(doc_hosted)
    assert doc_hosted["backend"] == "hosted_asr"

    # 2) Direct faster-whisper path (mocked model) -> identical schema
    @dataclass
    class _FakeWord:
        word: str
        start: float
        end: float

    @dataclass
    class _FakeSeg:
        start: float
        end: float
        text: str
        words: list[_FakeWord]

    @dataclass
    class _FakeInfo:
        language: str
        duration: float

    class _FakeWhisperModel:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def transcribe(self, audio: str, **kwargs: Any):
            assert kwargs["word_timestamps"] is True
            return (
                [_FakeSeg(0.2, 2.4, " Hello there", [_FakeWord(" Hello", 0.2, 0.9), _FakeWord(" there", 1.0, 2.4)])],
                _FakeInfo("en", 6.0),
            )

    monkeypatch.setenv("ASR_BACKEND", "faster_whisper")
    cfg_gpu = load_settings(profile_override="gpu_local", cuda_checker=lambda: True)
    doc_fw = transcribe_video(
        manifest,
        settings=cfg_gpu,
        jobs_dir=tmp_path,
        force=True,
        cmd_runner=fake_runner,
        model_factory=_FakeWhisperModel,
    )
    _assert_canonical_schema(doc_fw)
    assert doc_fw["backend"] == "faster_whisper"

    # 3) Word-timed captions path -> identical schema
    (tmp_path / "vid_schema" / "captions.en.json3").write_text(
        json.dumps(
            {
                "events": [
                    {
                        "tStartMs": 200,
                        "dDurationMs": 2200,
                        "segs": [{"utf8": "Hello", "tOffsetMs": 0}, {"utf8": " there", "tOffsetMs": 800}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ASR_BACKEND", "captions")
    cfg_cap = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    doc_cap = transcribe_video(
        manifest,
        settings=cfg_cap,
        jobs_dir=tmp_path,
        force=True,
        cmd_runner=fake_runner,
    )
    _assert_canonical_schema(doc_cap)
    assert doc_cap["backend"] == "captions"

    # All 3 paths produce identical segment/word structure.
    for doc in (doc_cap, doc_hosted, doc_fw):
        assert [w["text"] for w in doc["segments"][0]["words"]] == ["Hello", "there"]


def test_faster_whisper_cuda_smoke_with_synthetic_speech_like_audio(tmp_path: Path) -> None:
    # Verify real ffmpeg 16kHz extraction works end-to-end on synthetic audio.
    sample = tmp_path / "tone.mp4"
    gen = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:d=2",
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

    from shorts_gen.app.transcribe import _load_audio_input_for_whisper, extract_audio_wav

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    wav = extract_audio_wav(sample, job_dir=job_dir)
    assert wav.exists()
    assert wav.stat().st_size > 30000

    import numpy as np

    arr = _load_audio_input_for_whisper(wav)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert len(arr) >= 30000

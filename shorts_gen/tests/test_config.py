"""Unit tests for environment-driven config and CPU fallback."""

from __future__ import annotations

import pytest

from shorts_gen.app.config import load_settings, resolution_for_ratio


def test_gpu_local_defaults_with_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("PROFILE", "DEVICE", "ENCODER", "PRESET", "WHISPER_MODEL", "WHISPER_COMPUTE_TYPE", "LLM_BACKEND"):
        monkeypatch.delenv(var, raising=False)

    cfg = load_settings(profile_override="gpu_local", cuda_checker=lambda: True)
    assert cfg.profile == "gpu_local"
    assert cfg.device == "cuda"
    assert cfg.fallback_to_cpu is False
    assert cfg.encoder == "h264_nvenc"
    assert cfg.whisper_model == "distil-large-v3"
    assert cfg.whisper_compute_type == "int8_float16"
    assert cfg.short_edge == 1080
    assert cfg.target_dimensions("9:16") == (1080, 1920)
    assert cfg.target_dimensions("4:5") == (1080, 1350)
    assert cfg.target_dimensions("1:1") == (1080, 1080)
    assert cfg.target_dimensions("16:9") == (1920, 1080)


def test_gpu_local_auto_falls_back_when_cuda_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("PROFILE", "DEVICE", "ENCODER", "PRESET", "WHISPER_COMPUTE_TYPE"):
        monkeypatch.delenv(var, raising=False)

    cfg = load_settings(profile_override="gpu_local", cuda_checker=lambda: False)
    assert cfg.requested_device == "cuda"
    assert cfg.device == "cpu"
    assert cfg.fallback_to_cpu is True
    assert cfg.encoder == "libx264"
    assert cfg.preset == "veryfast"
    assert cfg.whisper_compute_type == "int8"


def test_cpu_fast_profile_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("PROFILE", "DEVICE", "ENCODER", "PRESET", "ASR_BACKEND", "LLM_BACKEND", "SHORT_EDGE"):
        monkeypatch.delenv(var, raising=False)

    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    assert cfg.profile == "cpu_fast"
    assert cfg.device == "cpu"
    assert cfg.asr_backend == "captions"
    assert cfg.llm_backend == "gemini"
    assert cfg.encoder == "libx264"
    assert cfg.preset == "veryfast"
    assert cfg.crf == 27
    assert cfg.short_edge == 720
    assert cfg.target_dimensions("9:16") == (720, 1280)


def test_env_overrides_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROFILE", "cpu_fast")
    monkeypatch.setenv("LLM_BACKEND", "ollama")
    monkeypatch.setenv("SHORT_EDGE", "1080")
    monkeypatch.setenv("MIN_CLIP_SEC", "20")

    cfg = load_settings(cuda_checker=lambda: False)
    assert cfg.llm_backend == "ollama"
    assert cfg.short_edge == 1080
    assert cfg.min_clip_sec == 20.0


def test_invalid_profile_and_ratio_raise() -> None:
    with pytest.raises(ValueError, match="Invalid PROFILE"):
        load_settings(profile_override="tpu_magic")
    with pytest.raises(ValueError, match="Unsupported ratio"):
        resolution_for_ratio("21:9", 1080)

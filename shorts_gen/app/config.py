"""Environment-driven configuration for shorts_gen."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

ProfileName = Literal["gpu_local", "cpu_fast"]
AspectRatio = Literal["9:16", "4:5", "1:1", "16:9"]

ASPECT_RATIO_FACTORS: dict[str, tuple[int, int]] = {
    "9:16": (9, 16),
    "4:5": (4, 5),
    "1:1": (1, 1),
    "16:9": (16, 9),
}


def detect_cuda_available() -> bool:
    """Return True if PyTorch or CTranslate2 reports an active CUDA device."""
    try:
        import torch

        if torch.cuda.is_available():
            return True
    except Exception:
        pass

    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except Exception:
        pass

    return False


def resolution_for_ratio(ratio: str, short_edge: int) -> tuple[int, int]:
    """Compute even (width, height) pixel dimensions for a target ratio and short edge."""
    if ratio not in ASPECT_RATIO_FACTORS:
        raise ValueError(
            f"Unsupported ratio '{ratio}'. Expected one of: {tuple(ASPECT_RATIO_FACTORS)}"
        )
    rw, rh = ASPECT_RATIO_FACTORS[ratio]
    if rw <= rh:
        width = short_edge
        height = round(short_edge * rh / rw)
    else:
        height = short_edge
        width = round(short_edge * rw / rh)
    # H.264 / NVENC require even dimensions.
    width -= width % 2
    height -= height % 2
    return width, height


@dataclass(frozen=True)
class ScoringWeights:
    """Weights for S = w_h*H + w_l*L + w_a*A + w_k*K."""

    heatmap: float = 0.30
    llm: float = 0.40
    audio: float = 0.15
    completeness: float = 0.15


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings for a single pipeline execution."""

    profile: ProfileName
    requested_device: str
    device: str
    cuda_available: bool
    fallback_to_cpu: bool

    asr_backend: str
    whisper_model: str
    whisper_compute_type: str
    llm_backend: str
    ollama_model: str
    ollama_base_url: str
    gemini_model: str

    encoder: str
    preset: str
    crf: int
    short_edge: int
    resolution: str
    nvenc_concurrency: int

    jobs_dir: Path
    min_clip_sec: float = 15.0
    max_clip_sec: float = 45.0
    window_stride_sec: float = 5.0
    min_gap_sec: float = 10.0
    auto_score_threshold: float = 0.6
    weights: ScoringWeights = field(default_factory=ScoringWeights)

    def target_dimensions(self, ratio: str = "9:16") -> tuple[int, int]:
        """Return (width, height) for the requested aspect ratio using active short_edge."""
        return resolution_for_ratio(ratio, self.short_edge)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def load_settings(
    profile_override: str | None = None,
    cuda_checker: Callable[[], bool] | None = None,
) -> Settings:
    """Build Settings from environment variables with automatic CPU fallback."""
    raw_profile = (profile_override or os.getenv("PROFILE") or "gpu_local").strip().lower()
    if raw_profile not in ("gpu_local", "cpu_fast"):
        raise ValueError(f"Invalid PROFILE '{raw_profile}'. Use 'gpu_local' or 'cpu_fast'.")
    profile: ProfileName = raw_profile  # type: ignore[assignment]

    cuda_available = (cuda_checker or detect_cuda_available)()

    if profile == "gpu_local":
        default_device = "cuda"
        default_asr = "faster_whisper"
        # Tuned for 6 GB VRAM (RTX 4050 Laptop): large-v3 + int8_float16 (~2.5 GB, multilingual)
        default_whisper_model = "large-v3"
        default_compute_type = "int8_float16"
        default_llm = "ollama"
        default_ollama_model = "qwen2.5:3b"
        default_encoder = "h264_nvenc"
        default_preset = "p4"
        default_crf = 23
        default_short_edge = 1080
        default_concurrency = 2
    else:
        default_device = "cpu"
        default_asr = "captions"
        default_whisper_model = "small"
        default_compute_type = "int8"
        default_llm = "gemini"
        default_ollama_model = "qwen2.5:3b"
        default_encoder = "libx264"
        default_preset = "veryfast"
        default_crf = 27
        default_short_edge = 720
        default_concurrency = 1

    requested_device = (os.getenv("DEVICE") or default_device).strip().lower()
    fallback_to_cpu = requested_device == "cuda" and not cuda_available
    effective_device = "cpu" if fallback_to_cpu else requested_device

    encoder = (os.getenv("ENCODER") or default_encoder).strip()
    preset = (os.getenv("PRESET") or default_preset).strip()
    whisper_compute_type = (os.getenv("WHISPER_COMPUTE_TYPE") or default_compute_type).strip()

    if fallback_to_cpu:
        if encoder == "h264_nvenc":
            encoder = "libx264"
            preset = os.getenv("PRESET") or "veryfast"
        if whisper_compute_type in ("float16", "int8_float16"):
            whisper_compute_type = "int8"

    short_edge = _env_int("SHORT_EDGE", default_short_edge)
    default_res = f"{short_edge}x{round(short_edge * 16 / 9)}"
    resolution = (os.getenv("RESOLUTION") or default_res).strip()

    return Settings(
        profile=profile,
        requested_device=requested_device,
        device=effective_device,
        cuda_available=cuda_available,
        fallback_to_cpu=fallback_to_cpu,
        asr_backend=(os.getenv("ASR_BACKEND") or default_asr).strip(),
        whisper_model=(os.getenv("WHISPER_MODEL") or default_whisper_model).strip(),
        whisper_compute_type=whisper_compute_type,
        llm_backend=(os.getenv("LLM_BACKEND") or default_llm).strip(),
        ollama_model=(os.getenv("OLLAMA_MODEL") or default_ollama_model).strip(),
        ollama_base_url=(os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip(),
        gemini_model=(os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite").strip(),
        encoder=encoder,
        preset=preset,
        crf=_env_int("CRF", default_crf),
        short_edge=short_edge,
        resolution=resolution,
        nvenc_concurrency=_env_int("NVENC_CONCURRENCY", default_concurrency),
        jobs_dir=Path(os.getenv("JOBS_DIR") or "jobs"),
        min_clip_sec=_env_float("MIN_CLIP_SEC", 15.0),
        max_clip_sec=_env_float("MAX_CLIP_SEC", 45.0),
        window_stride_sec=_env_float("WINDOW_STRIDE_SEC", 5.0),
        min_gap_sec=_env_float("MIN_GAP_SEC", 10.0),
        auto_score_threshold=_env_float("AUTO_SCORE_THRESHOLD", 0.6),
    )

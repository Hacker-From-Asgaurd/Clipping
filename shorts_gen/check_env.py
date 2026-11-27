"""Environment and capability diagnostic script for shorts_gen."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Ensure `shorts_gen` is importable whether run as `python check_env.py` or `python -m shorts_gen.check_env`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shorts_gen.app.config import load_settings  # noqa: E402


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _check_torch() -> dict[str, Any]:
    info: dict[str, Any] = {"installed": False, "version": None, "cuda_available": False, "gpus": []}
    try:
        import torch

        info["installed"] = True
        info["version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                info["gpus"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "vram_mb": round(props.total_memory / (1024 * 1024)),
                    }
                )
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _check_ctranslate2() -> dict[str, Any]:
    info: dict[str, Any] = {"installed": False, "version": _pkg_version("ctranslate2"), "cuda_devices": 0}
    try:
        import ctranslate2

        info["installed"] = True
        info["cuda_devices"] = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        if info["version"] is not None:
            info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _run_ffmpeg_query(args: list[str]) -> str:
    proc = subprocess.run(
        ["ffmpeg", *args],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return (proc.stdout or "") + "\n" + (proc.stderr or "")


def _check_ffmpeg() -> dict[str, Any]:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return {"installed": False, "path": None, "nvenc": False, "libx264": False, "libass": False}

    version_line = _run_ffmpeg_query(["-version"]).splitlines()[0] if ffmpeg_path else None
    encoders_out = _run_ffmpeg_query(["-hide_banner", "-encoders"])
    filters_out = _run_ffmpeg_query(["-hide_banner", "-filters"])

    return {
        "installed": True,
        "path": ffmpeg_path,
        "version": version_line,
        "nvenc": "h264_nvenc" in encoders_out,
        "libx264": "libx264" in encoders_out,
        "libass": " ass " in filters_out,
    }


def collect_report(profile: str | None = None) -> dict[str, Any]:
    """Gather environment capabilities and resolved profile settings."""
    packages = [
        "yt-dlp",
        "faster-whisper",
        "ctranslate2",
        "torch",
        "opencv-python-headless",
        "fastapi",
        "gradio",
        "google-genai",
        "httpx",
        "pytest",
    ]
    profiles_to_check = ["gpu_local", "cpu_fast"] if profile is None else [profile]
    resolved_profiles: dict[str, Any] = {}
    for prof in profiles_to_check:
        settings = load_settings(profile_override=prof)
        data = asdict(settings)
        data["jobs_dir"] = str(data["jobs_dir"])
        resolved_profiles[prof] = data

    return {
        "python": sys.version.split()[0],
        "torch": _check_torch(),
        "ctranslate2": _check_ctranslate2(),
        "ffmpeg": _check_ffmpeg(),
        "packages": {pkg: _pkg_version(pkg) for pkg in packages},
        "profiles": resolved_profiles,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUDA, ffmpeg, and profile configuration.")
    parser.add_argument("--profile", choices=["gpu_local", "cpu_fast"], default=None)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")
    args = parser.parse_args()

    report = collect_report(profile=args.profile)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"Python:      {report['python']}")
    t = report["torch"]
    print(f"PyTorch:     {t.get('version') or 'MISSING'} (cuda={t.get('cuda_available')})")
    for gpu in t.get("gpus", []):
        print(f"  GPU[{gpu['index']}]:    {gpu['name']} ({gpu['vram_mb']} MiB)")
    ct2 = report["ctranslate2"]
    print(f"CTranslate2: {ct2.get('version') or 'MISSING'} (cuda_devices={ct2.get('cuda_devices')})")
    ff = report["ffmpeg"]
    print(
        f"FFmpeg:      {'OK' if ff['installed'] else 'MISSING'} "
        f"(h264_nvenc={ff['nvenc']}, libx264={ff['libx264']}, ass={ff['libass']})"
    )
    print("\nPackages:")
    for pkg, ver in report["packages"].items():
        print(f"  {pkg:<24} {ver or 'MISSING'}")
    print("\nResolved Profiles:")
    for prof, cfg in report["profiles"].items():
        print(
            f"  {prof}: device={cfg['device']} (fallback={cfg['fallback_to_cpu']}), "
            f"asr={cfg['asr_backend']} ({cfg['whisper_model']}/{cfg['whisper_compute_type']}), "
            f"llm={cfg['llm_backend']}, encoder={cfg['encoder']} ({cfg['preset']}), "
            f"short_edge={cfg['short_edge']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

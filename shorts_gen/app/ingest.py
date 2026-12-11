"""Stage 1: Video ingestion from YouTube URLs or local file uploads."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from shorts_gen.app.timing import stage_timer

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_BOT_BLOCK_MSG = (
    "YouTube blocked the download. Set YTDLP_COOKIES_FROM_BROWSER or use --file / upload."
)


def ytdlp_cookie_args() -> list[str]:
    """Return optional yt-dlp cookie CLI flags from environment without logging secrets."""
    args: list[str] = []
    browser = (os.getenv("YTDLP_COOKIES_FROM_BROWSER") or "").strip()
    cookies_file = (os.getenv("YTDLP_COOKIES_FILE") or "").strip()
    if browser:
        args.extend(["--cookies-from-browser", browser])
    if cookies_file:
        args.extend(["--cookies", cookies_file])
    return args


def is_youtube_bot_block(stderr: str) -> bool:
    """Return True if yt-dlp stderr reports YouTube's anti-bot sign-in prompt."""
    normalized = (stderr or "").replace("\u2019", "'").lower()
    return "sign in to confirm you're not a bot" in normalized


def format_ytdlp_error(action: str, stderr: str) -> str:
    """Build a safe user-facing yt-dlp error message."""
    if is_youtube_bot_block(stderr):
        return YOUTUBE_BOT_BLOCK_MSG
    return f"yt-dlp {action} failed: {stderr.strip()}"


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def extract_video_id(source_url: str) -> str:
    """Extract a deterministic video_id from a YouTube URL or fall back to a URL hash."""
    parsed = urlparse(source_url.strip())
    host = parsed.netloc.lower().removeprefix("www.")

    if host in ("youtu.be",):
        candidate = parsed.path.strip("/").split("/")[0]
        if _YT_ID_RE.match(candidate):
            return candidate
    elif "youtube.com" in host or "youtube-nocookie.com" in host:
        qs_id = parse_qs(parsed.query).get("v", [None])[0]
        if qs_id and _YT_ID_RE.match(qs_id):
            return qs_id
        parts = [p for p in parsed.path.split("/") if p]
        for idx, part in enumerate(parts):
            if part in ("shorts", "live", "embed", "v") and idx + 1 < len(parts):
                candidate = parts[idx + 1]
                if _YT_ID_RE.match(candidate):
                    return candidate

    digest = hashlib.sha1(source_url.strip().encode("utf-8")).hexdigest()[:12]
    return f"url_{digest}"


def probe_media(media_path: Path | str, cmd_runner: CommandRunner | None = None) -> dict[str, Any]:
    """Return ffprobe JSON metadata for a local media file."""
    runner = cmd_runner or _default_runner
    proc = runner(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ]
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {media_path}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def probe_duration(media_path: Path | str, cmd_runner: CommandRunner | None = None) -> float:
    """Return media duration in seconds using ffprobe."""
    data = probe_media(media_path, cmd_runner=cmd_runner)
    raw = data.get("format", {}).get("duration")
    if raw is None:
        raise RuntimeError(f"ffprobe did not return duration for {media_path}")
    return float(raw)


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def _find_downloaded_file(directory: Path, stem: str) -> Path | None:
    for candidate in sorted(directory.glob(f"{stem}.*")):
        if candidate.suffix not in (".part", ".ytdl", ".tmp", ".json"):
            return candidate
    return None


def from_url(
    url: str,
    jobs_dir: Path | str = "jobs",
    analysis_height: int = 360,
    force: bool = False,
    cmd_runner: CommandRunner | None = None,
) -> dict[str, Any]:
    """Fetch yt-dlp metadata (including heatmap if available) and 360p analysis media."""
    runner = cmd_runner or _default_runner
    video_id = extract_video_id(url)
    job_dir = Path(jobs_dir) / video_id
    manifest_path = job_dir / "ingest.json"
    info_path = job_dir / "info.json"

    if not force and manifest_path.exists():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        media_p = cached.get("analysis_media_path")
        if media_p and Path(media_p).exists():
            return cached

    job_dir.mkdir(parents=True, exist_ok=True)

    with stage_timer(video_id, "ingest", jobs_dir=jobs_dir, metadata={"source_type": "url"}):
        cookie_args = ytdlp_cookie_args()
        info_proc = runner(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--dump-single-json",
                "--no-playlist",
                "--no-warnings",
                *cookie_args,
                url,
            ]
        )
        if info_proc.returncode != 0:
            raise RuntimeError(format_ytdlp_error("metadata fetch", info_proc.stderr))

        info_data = json.loads(info_proc.stdout)
        canonical_id = str(info_data.get("id") or video_id)
        if canonical_id != video_id and _YT_ID_RE.match(canonical_id):
            video_id = canonical_id
            job_dir = Path(jobs_dir) / video_id
            job_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = job_dir / "ingest.json"
            info_path = job_dir / "info.json"

        _write_json(info_path, info_data)

        fmt = (
            f"bv*[height<={analysis_height}][ext=mp4]+ba[ext=m4a]/"
            f"b[height<={analysis_height}][ext=mp4]/"
            f"bv*[height<={analysis_height}]+ba/"
            f"b[height<={analysis_height}]/best"
        )
        out_template = str(job_dir / "analysis.%(ext)s")
        dl_proc = runner(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "-f",
                fmt,
                "--merge-output-format",
                "mp4",
                "--no-playlist",
                "--no-warnings",
                *cookie_args,
                "-o",
                out_template,
                url,
            ]
        )
        if dl_proc.returncode != 0:
            raise RuntimeError(format_ytdlp_error("analysis download", dl_proc.stderr))

        media_file = _find_downloaded_file(job_dir, "analysis")
        if media_file is None:
            raise FileNotFoundError(f"Downloaded analysis media not found in {job_dir}")

        heatmap = info_data.get("heatmap")
        manifest: dict[str, Any] = {
            "video_id": video_id,
            "source_type": "url",
            "source_ref": url,
            "title": info_data.get("title") or video_id,
            "duration": float(info_data.get("duration") or 0.0),
            "analysis_media_path": str(media_file.resolve()),
            "info_json_path": str(info_path.resolve()),
            "has_heatmap": bool(heatmap),
            "heatmap": heatmap if heatmap else None,
        }
        _write_json(manifest_path, manifest)

    return manifest


def from_upload(
    file_path: Path | str,
    video_id: str | None = None,
    jobs_dir: Path | str = "jobs",
    force: bool = False,
    cmd_runner: CommandRunner | None = None,
) -> dict[str, Any]:
    """Ingest a local uploaded video file into jobs/<video_id>/."""
    src = Path(file_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Uploaded file not found: {src}")

    if video_id is None:
        digest = hashlib.sha1(f"{src.name}:{src.stat().st_size}".encode("utf-8")).hexdigest()[:10]
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", src.stem).strip("_")[:24] or "upload"
        video_id = f"{safe_stem}_{digest}"

    job_dir = Path(jobs_dir) / video_id
    manifest_path = job_dir / "ingest.json"
    if not force and manifest_path.exists():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        media_p = cached.get("analysis_media_path")
        if media_p and Path(media_p).exists():
            return cached

    job_dir.mkdir(parents=True, exist_ok=True)
    with stage_timer(video_id, "ingest", jobs_dir=jobs_dir, metadata={"source_type": "upload"}):
        dest = job_dir / f"source{src.suffix or '.mp4'}"
        if src != dest:
            shutil.copy2(src, dest)
        duration = probe_duration(dest, cmd_runner=cmd_runner)
        manifest: dict[str, Any] = {
            "video_id": video_id,
            "source_type": "upload",
            "source_ref": str(src),
            "title": src.stem,
            "duration": duration,
            "analysis_media_path": str(dest.resolve()),
            "info_json_path": None,
            "has_heatmap": False,
            "heatmap": None,
        }
        _write_json(manifest_path, manifest)

    return manifest


def fetch_range(
    source: str | Path,
    start: float,
    end: float,
    video_id: str,
    quality: int = 1080,
    jobs_dir: Path | str = "jobs",
    force: bool = False,
    cmd_runner: CommandRunner | None = None,
) -> Path:
    """Fetch a [start, end] clip range via yt-dlp --download-sections or local ffmpeg trim."""
    if start < 0 or end <= start:
        raise ValueError(f"Invalid range [{start}, {end}]; require 0 <= start < end.")

    runner = cmd_runner or _default_runner
    ranges_dir = Path(jobs_dir) / video_id / "ranges"
    ranges_dir.mkdir(parents=True, exist_ok=True)
    target = ranges_dir / f"range_{start:.2f}_{end:.2f}_{quality}p.mp4"

    if not force and target.exists() and target.stat().st_size > 0:
        return target

    source_str = str(source)
    is_url = source_str.startswith(("http://", "https://"))

    if is_url:
        fmt = (
            f"bv*[height<={quality}][ext=mp4]+ba[ext=m4a]/"
            f"b[height<={quality}][ext=mp4]/"
            f"bv*[height<={quality}]+ba/"
            f"b[height<={quality}]/best"
        )
        section = f"*{start:.3f}-{end:.3f}"
        stem = target.stem
        out_tpl = str(ranges_dir / f"{stem}.%(ext)s")
        proc = runner(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--download-sections",
                section,
                "--force-keyframes-at-cuts",
                "-f",
                fmt,
                "--merge-output-format",
                "mp4",
                "--no-playlist",
                "--no-warnings",
                *ytdlp_cookie_args(),
                "-o",
                out_tpl,
                source_str,
            ]
        )
        if proc.returncode != 0:
            raise RuntimeError(format_ytdlp_error("range download", proc.stderr))
        produced = _find_downloaded_file(ranges_dir, stem)
        if produced is None:
            raise FileNotFoundError(f"Expected range output matching {stem} in {ranges_dir}")
        if produced != target:
            produced.replace(target)
        return target

    local_src = Path(source_str)
    if not local_src.exists():
        raise FileNotFoundError(f"Local source media not found: {local_src}")

    duration = end - start
    proc = runner(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(local_src),
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(target),
        ]
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg range trim failed: {proc.stderr.strip()}")
    if not target.exists():
        raise FileNotFoundError(f"Expected trimmed range file at {target}")
    return target


def download_full_media(
    url: str,
    video_id: str,
    quality: int = 1080,
    jobs_dir: Path | str = "jobs",
    force: bool = False,
    cmd_runner: CommandRunner | None = None,
) -> Path:
    """Download the full video once at target quality for continuous multi-part splitting."""
    runner = cmd_runner or _default_runner
    job_dir = Path(jobs_dir) / video_id
    job_dir.mkdir(parents=True, exist_ok=True)
    target = job_dir / f"full_{quality}p.mp4"
    if not force and target.exists() and target.stat().st_size > 0:
        return target

    fmt = (
        f"bv*[height<={quality}][ext=mp4]+ba[ext=m4a]/"
        f"b[height<={quality}][ext=mp4]/"
        f"bv*[height<={quality}]+ba/"
        f"b[height<={quality}]/best"
    )
    stem = target.stem
    out_tpl = str(job_dir / f"{stem}.%(ext)s")
    proc = runner(
        [
            sys.executable,
            "-m",
            "yt_dlp",
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "--no-playlist",
            "--no-warnings",
            *ytdlp_cookie_args(),
            "-o",
            out_tpl,
            str(url),
        ]
    )
    if proc.returncode != 0:
        raise RuntimeError(format_ytdlp_error("full download", proc.stderr))
    produced = _find_downloaded_file(job_dir, stem)
    if produced is None:
        raise FileNotFoundError(f"Expected downloaded video matching {stem} in {job_dir}")
    if produced != target:
        produced.replace(target)
    return target

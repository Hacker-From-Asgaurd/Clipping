"""Stage 8: Single-pass ffmpeg clip rendering (NVENC on GPU, libx264 on CPU)."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from shorts_gen.app.config import Settings, load_settings
from shorts_gen.app.ingest import probe_media
from shorts_gen.app.reframe import build_ffmpeg_video_filter_args
from shorts_gen.app.subtitles import ffmpeg_ass_filter_arg
from shorts_gen.app.timing import stage_timer

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def build_render_command(
    input_media: Path | str,
    output_mp4: Path | str,
    seek_start: float,
    duration: float,
    reframe_plan: dict[str, Any],
    settings: Settings,
    ass_path: Path | str | None = None,
    use_hwaccel_decode: bool = True,
) -> list[str]:
    """Build a single-pass ffmpeg command combining input -ss, crop/scale, ASS, and encode."""
    cmd: list[str] = ["ffmpeg", "-y", "-hide_banner"]

    is_nvenc = settings.encoder == "h264_nvenc"
    if is_nvenc and use_hwaccel_decode:
        cmd.extend(["-hwaccel", "cuda"])

    # Input-side seeking resets timestamps to 0 so crop expr and ASS timings align cleanly.
    cmd.extend(["-ss", f"{max(0.0, seek_start):.3f}", "-t", f"{max(0.1, duration):.3f}", "-i", str(input_media)])

    sub_filter = ffmpeg_ass_filter_arg(ass_path) if ass_path else None
    filter_args, map_label = build_ffmpeg_video_filter_args(reframe_plan, subtitle_filter=sub_filter)
    cmd.extend(filter_args)

    if map_label:
        cmd.extend(["-map", map_label, "-map", "0:a?"])
    else:
        cmd.extend(["-map", "0:v:0", "-map", "0:a?"])

    if is_nvenc:
        cmd.extend(
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                settings.preset,
                "-rc",
                "vbr",
                "-cq",
                str(settings.crf),
                "-b:v",
                "0",
            ]
        )
    else:
        cmd.extend(
            [
                "-c:v",
                settings.encoder,
                "-preset",
                settings.preset,
                "-crf",
                str(settings.crf),
                "-threads",
                "0",
            ]
        )

    cmd.extend(
        [
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    )
    return cmd


def render_clip(
    input_media: Path | str,
    seek_start: float,
    duration: float,
    reframe_plan: dict[str, Any],
    settings: Settings | None = None,
    ass_path: Path | str | None = None,
    video_id: str | None = None,
    clip_index: int = 1,
    ratio: str = "9:16",
    jobs_dir: Path | str | None = None,
    output_path: Path | str | None = None,
    force: bool = False,
    cmd_runner: CommandRunner | None = None,
) -> dict[str, Any]:
    """Render one reframed, subtitled clip in a single ffmpeg pass."""
    cfg = settings or load_settings()
    base_jobs = Path(jobs_dir) if jobs_dir is not None else cfg.jobs_dir
    runner = cmd_runner or _default_runner
    ratio_tag = ratio.replace(":", "x")

    if output_path is not None:
        out_mp4 = Path(output_path)
    elif video_id:
        out_mp4 = base_jobs / video_id / "clips" / f"clip_{clip_index:02d}_{ratio_tag}.mp4"
    else:
        out_mp4 = base_jobs / f"clip_{clip_index:02d}_{ratio_tag}.mp4"

    def _run() -> dict[str, Any]:
        if not force and out_mp4.exists() and out_mp4.stat().st_size > 0:
            meta = probe_media(out_mp4, cmd_runner=runner) if cmd_runner is None else {}
            streams = meta.get("streams") or []
            return {
                "output_path": str(out_mp4.resolve()),
                "encoder": cfg.encoder,
                "duration": float(meta.get("format", {}).get("duration") or duration),
                "has_audio": any(s.get("codec_type") == "audio" for s in streams),
                "has_video": any(s.get("codec_type") == "video" for s in streams) if streams else True,
                "file_size_bytes": out_mp4.stat().st_size,
                "cached": True,
            }

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = build_render_command(
            input_media=input_media,
            output_mp4=out_mp4,
            seek_start=seek_start,
            duration=duration,
            reframe_plan=reframe_plan,
            settings=cfg,
            ass_path=ass_path,
            use_hwaccel_decode=True,
        )
        proc = runner(cmd)

        # If -hwaccel cuda decode fails for a specific pixel/codec format, retry NVENC with CPU decode.
        if proc.returncode != 0 and cfg.encoder == "h264_nvenc":
            fallback_cmd = build_render_command(
                input_media=input_media,
                output_mp4=out_mp4,
                seek_start=seek_start,
                duration=duration,
                reframe_plan=reframe_plan,
                settings=cfg,
                ass_path=ass_path,
                use_hwaccel_decode=False,
            )
            proc = runner(fallback_cmd)

        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg render failed: {proc.stderr.strip()}")
        if not out_mp4.exists() or out_mp4.stat().st_size == 0:
            raise FileNotFoundError(f"Rendered output missing or empty: {out_mp4}")

        meta = probe_media(out_mp4, cmd_runner=runner) if cmd_runner is None else {}
        streams = meta.get("streams") or []
        return {
            "output_path": str(out_mp4.resolve()),
            "encoder": cfg.encoder,
            "duration": float(meta.get("format", {}).get("duration") or duration),
            "has_audio": any(s.get("codec_type") == "audio" for s in streams),
            "has_video": any(s.get("codec_type") == "video" for s in streams) if streams else True,
            "file_size_bytes": out_mp4.stat().st_size,
            "cached": False,
        }

    if video_id:
        with stage_timer(
            video_id,
            f"render_clip{clip_index}",
            jobs_dir=base_jobs,
            metadata={"encoder": cfg.encoder, "ratio": ratio},
        ):
            return _run()
    return _run()


def render_clips_batch(
    jobs: list[dict[str, Any]],
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Render a list of clip render specs respecting settings.nvenc_concurrency."""
    cfg = settings or load_settings()
    workers = max(1, cfg.nvenc_concurrency if cfg.encoder == "h264_nvenc" else 1)
    if workers == 1 or len(jobs) <= 1:
        return [render_clip(settings=cfg, **job) for job in jobs]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(render_clip, settings=cfg, **job) for job in jobs]
        return [fut.result() for fut in futures]

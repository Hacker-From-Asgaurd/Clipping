"""Stage 9: End-to-end pipeline orchestration, ZIP packaging, and temp-file cleanup."""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from shorts_gen.app.config import Settings, load_settings
from shorts_gen.app.ingest import CommandRunner, fetch_range, from_upload, from_url
from shorts_gen.app.reframe import FaceDetector, plan_reframe
from shorts_gen.app.render import render_clips_batch
from shorts_gen.app.score import LLMBackend, score_candidates
from shorts_gen.app.select import select_clips
from shorts_gen.app.shortlist import shortlist_candidates
from shorts_gen.app.subtitles import generate_subtitles
from shorts_gen.app.timing import load_timings
from shorts_gen.app.transcribe import transcribe_video


def create_clips_zip(
    clip_paths: list[Path | str],
    zip_path: Path,
) -> Path:
    """Package rendered MP4 clips into a single downloadable ZIP archive."""
    if not clip_paths:
        raise ValueError("Cannot create ZIP archive: 0 clips were produced.")

    resolved_paths: list[Path] = []
    for path in clip_paths:
        p = Path(path)
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Rendered clip file is missing or empty: {p}")
        resolved_paths.append(p)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in resolved_paths:
            zf.write(p, arcname=p.name)
    tmp_zip.replace(zip_path)
    return zip_path


def cleanup_old_jobs(
    jobs_dir: Path | str,
    max_age_hours: float = 24.0,
    keep_latest: int = 10,
) -> list[str]:
    """Remove stale job directories beyond retention limits to keep disk usage bounded."""
    root = Path(jobs_dir)
    if not root.exists():
        return []

    now = time.time()
    cutoff = now - max_age_hours * 3600.0
    dirs = [d for d in root.iterdir() if d.is_dir()]
    dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)

    removed: list[str] = []
    for idx, job_dir in enumerate(dirs):
        if idx >= keep_latest or job_dir.stat().st_mtime < cutoff:
            shutil.rmtree(job_dir, ignore_errors=True)
            removed.append(job_dir.name)
    return removed


def run_pipeline(
    url: str | None = None,
    file_path: Path | str | None = None,
    count: int | str | None = "auto",
    ratio: str = "9:16",
    highlight: bool = True,
    fallback: str = "blur_letterbox",
    settings: Settings | None = None,
    jobs_dir: Path | str | None = None,
    force: bool = False,
    llm_backend: LLMBackend | None = None,
    face_detector: FaceDetector | None = None,
    cmd_runner: CommandRunner | None = None,
    model_factory: Callable[..., Any] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute the full shorts_gen pipeline with per-stage caching."""
    if not url and not file_path:
        raise ValueError("Provide either 'url' or 'file_path'.")

    cfg = settings or load_settings()
    base_jobs = Path(jobs_dir) if jobs_dir is not None else cfg.jobs_dir

    def _notify(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    _notify("Stage 1/8: Ingesting media...")
    if url:
        manifest = from_url(url=url, jobs_dir=base_jobs, force=force, cmd_runner=cmd_runner)
    else:
        manifest = from_upload(file_path=str(file_path), jobs_dir=base_jobs, force=force, cmd_runner=cmd_runner)

    video_id = str(manifest["video_id"])
    job_dir = base_jobs / video_id

    _notify("Stage 2/8: Transcribing with word timestamps...")
    transcript = transcribe_video(
        manifest=manifest,
        settings=cfg,
        jobs_dir=base_jobs,
        force=force,
        cmd_runner=cmd_runner,
        model_factory=model_factory,
    )

    _notify("Stage 3/8: Shortlisting candidate windows...")
    shortlist_res = shortlist_candidates(
        manifest=manifest,
        transcript=transcript,
        count=count,
        settings=cfg,
        jobs_dir=base_jobs,
        force=force,
        cmd_runner=cmd_runner,
    )

    _notify("Stage 4/8: Scoring candidate moments...")
    scores_res = score_candidates(
        shortlist_result=shortlist_res,
        settings=cfg,
        backend=llm_backend,
        jobs_dir=base_jobs,
        force=force,
    )

    _notify("Stage 5/8: Selecting final clips...")
    selected_res = select_clips(
        scores_result=scores_res,
        transcript=transcript,
        count=count,
        settings=cfg,
        jobs_dir=base_jobs,
        force=force,
    )

    selected_clips = selected_res.get("clips") or []
    if not selected_clips:
        raise RuntimeError("No clips could be selected from the video (0 clips).")

    render_jobs: list[dict[str, Any]] = []
    clip_metadata: list[dict[str, Any]] = []

    for idx, clip in enumerate(selected_clips, start=1):
        c_start = float(clip["start"])
        c_end = float(clip["end"])
        c_dur = max(0.1, c_end - c_start)

        if manifest["source_type"] == "url":
            _notify(f"Stage 6/8: Fetching high-res range for clip {idx}/{len(selected_clips)}...")
            clip_media = fetch_range(
                source=manifest["source_ref"],
                start=c_start,
                end=c_end,
                video_id=video_id,
                quality=cfg.short_edge,
                jobs_dir=base_jobs,
                force=force,
                cmd_runner=cmd_runner,
            )
            seek_start = 0.0
            reframe_start, reframe_end = 0.0, c_dur
        else:
            clip_media = Path(manifest["analysis_media_path"])
            seek_start = c_start
            reframe_start, reframe_end = c_start, c_end

        _notify(f"Stage 6/8: Reframing clip {idx}/{len(selected_clips)} ({ratio})...")
        reframe_plan = plan_reframe(
            media_path=clip_media,
            start=reframe_start,
            end=reframe_end,
            ratio=ratio,
            video_id=video_id,
            clip_index=idx,
            settings=cfg,
            jobs_dir=base_jobs,
            fallback=fallback,
            detector=face_detector,
            force=force,
        )

        _notify(f"Stage 7/8: Generating subtitles for clip {idx}/{len(selected_clips)}...")
        sub_res = generate_subtitles(
            transcript=transcript,
            clip_start=c_start,
            clip_end=c_end,
            ratio=ratio,
            video_id=video_id,
            clip_index=idx,
            highlight=highlight,
            settings=cfg,
            jobs_dir=base_jobs,
            force=force,
        )

        render_jobs.append(
            {
                "input_media": clip_media,
                "seek_start": seek_start,
                "duration": c_dur,
                "reframe_plan": reframe_plan,
                "ass_path": sub_res["ass_path"],
                "video_id": video_id,
                "clip_index": idx,
                "ratio": ratio,
                "jobs_dir": base_jobs,
                "force": force,
                "cmd_runner": cmd_runner,
            }
        )
        clip_metadata.append(
            {
                "rank": idx,
                "start": c_start,
                "end": c_end,
                "duration": round(c_dur, 3),
                "score": clip.get("score"),
                "low_confidence": bool(clip.get("low_confidence", False)),
                "reason": clip.get("reason"),
                "reframe_mode": reframe_plan.get("mode"),
                "ass_path": sub_res["ass_path"],
            }
        )

    _notify("Stage 8/8: Rendering final clips...")
    rendered = render_clips_batch(render_jobs, settings=cfg)
    for meta, ren in zip(clip_metadata, rendered):
        meta.update(ren)

    ratio_tag = ratio.replace(":", "x")
    zip_path = create_clips_zip(
        [m["output_path"] for m in clip_metadata],
        zip_path=job_dir / f"shorts_{ratio_tag}.zip",
    )
    timings = load_timings(video_id, jobs_dir=base_jobs)

    summary = {
        "video_id": video_id,
        "title": manifest.get("title"),
        "profile": cfg.profile,
        "device": cfg.device,
        "encoder": cfg.encoder,
        "ratio": ratio,
        "requested_count": count,
        "low_confidence": bool(selected_res.get("low_confidence", False)),
        "clip_count": len(clip_metadata),
        "clips": clip_metadata,
        "zip_path": str(zip_path.resolve()),
        "timings": timings,
    }
    (job_dir / f"result_{ratio_tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _notify("Done.")
    return summary

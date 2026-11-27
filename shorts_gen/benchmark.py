"""Phase 10: Benchmark runner comparing CPU presets (ultrafast/veryfast/faster), resolutions, and NVENC."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shorts_gen.app.config import detect_cuda_available, load_settings  # noqa: E402
from shorts_gen.app.ingest import from_upload  # noqa: E402
from shorts_gen.app.reframe import plan_reframe  # noqa: E402
from shorts_gen.app.render import render_clip  # noqa: E402
from shorts_gen.app.select import select_clips  # noqa: E402
from shorts_gen.app.shortlist import shortlist_candidates  # noqa: E402
from shorts_gen.app.subtitles import generate_subtitles  # noqa: E402
from shorts_gen.app.timing import load_timings  # noqa: E402


def generate_synthetic_video(path: Path, duration_sec: int = 600) -> Path:
    """Create a synthetic 1280x720 MP4 test video of duration_sec for reproducible benchmarking."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration_sec}:size=1280x720:rate=30",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_sec}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "28",
            "-c:a",
            "aac",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed generating synthetic video: {proc.stderr.strip()}")
    return path


def _synthetic_transcript(video_id: str, duration: float) -> dict[str, Any]:
    """Build deterministic word-timed transcript spanning duration for analysis/caption benchmarks."""
    segments: list[dict[str, Any]] = []
    t = 0.0
    seg_id = 0
    while t + 4.0 <= duration:
        words = [
            {"text": "Benchmark", "start": round(t + 0.1, 3), "end": round(t + 0.9, 3)},
            {"text": "highlight", "start": round(t + 1.0, 3), "end": round(t + 1.8, 3)},
            {"text": "clip!", "start": round(t + 1.9, 3), "end": round(t + 3.2, 3)},
        ]
        segments.append(
            {
                "id": seg_id,
                "start": words[0]["start"],
                "end": words[-1]["end"],
                "text": "Benchmark highlight clip!",
                "words": words,
            }
        )
        seg_id += 1
        t += 5.0
    return {
        "video_id": video_id,
        "backend": "synthetic",
        "language": "en",
        "duration": duration,
        "segments": segments,
    }


def format_benchmark_table(rows: list[dict[str, Any]]) -> str:
    """Format benchmark rows into a Markdown table."""
    lines = [
        "| Config | Encoder | Preset | Resolution | Ingest (s) | Shortlist (s) | Reframe (s) | Subtitles (s) | Render (s) | Total (s) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['encoder']} | {r['preset']} | {r['resolution']} | "
            f"{r['ingest_s']:.2f} | {r['shortlist_s']:.2f} | {r['reframe_s']:.2f} | "
            f"{r['subtitles_s']:.2f} | {r['render_s']:.2f} | {r['total_s']:.2f} |"
        )
    return "\n".join(lines)


def run_benchmark(
    video_path: Path | None = None,
    duration_sec: int = 600,
    presets: tuple[str, ...] = ("ultrafast", "veryfast", "faster"),
    short_edges: tuple[int, ...] = (720, 1080),
    include_gpu: bool = True,
    ratio: str = "9:16",
    clip_count: int = 1,
    jobs_dir: Path | str = "jobs_bench",
) -> dict[str, Any]:
    """Run preset x resolution benchmarks and summarize per-stage timings from timings.json."""
    bench_root = Path(jobs_dir)
    bench_root.mkdir(parents=True, exist_ok=True)
    src = video_path or generate_synthetic_video(bench_root / f"synthetic_{duration_sec}s.mp4", duration_sec)

    base_vid = f"bench_{duration_sec}s"
    manifest = from_upload(src, video_id=base_vid, jobs_dir=bench_root)
    dur = float(manifest["duration"])
    transcript = _synthetic_transcript(base_vid, dur)

    cpu_cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    shortlist_res = shortlist_candidates(
        manifest=manifest,
        transcript=transcript,
        count=clip_count,
        settings=cpu_cfg,
        jobs_dir=bench_root,
        rms_timeline_override=[(float(s), -20.0) for s in range(max(1, int(dur)))],
    )
    scores_res = {
        "video_id": base_vid,
        "duration": dur,
        "clips": [
            {
                "start": c["start"],
                "end": c["end"],
                "score": 0.9 - idx * 0.05,
                "reason": "Benchmark peak",
            }
            for idx, c in enumerate(shortlist_res["candidates"])
        ],
    }
    selected = select_clips(scores_res, transcript, count=clip_count, settings=cpu_cfg, jobs_dir=bench_root)
    clip = selected["clips"][0]

    base_timings = load_timings(base_vid, jobs_dir=bench_root).get("stages", {})
    ingest_s = float(base_timings.get("ingest", {}).get("wall_seconds", 0.0))
    shortlist_s = float(base_timings.get("shortlist", {}).get("wall_seconds", 0.0))

    configs: list[tuple[str, str, str, int, str]] = []
    for edge in short_edges:
        for preset in presets:
            configs.append((f"cpu_{preset}_{edge}p", "libx264", preset, edge, "cpu_fast"))
    if include_gpu and detect_cuda_available():
        for edge in short_edges:
            configs.append((f"gpu_nvenc_p4_{edge}p", "h264_nvenc", "p4", edge, "gpu_local"))

    rows: list[dict[str, Any]] = []
    for label, encoder, preset, edge, profile in configs:
        run_vid = f"{base_vid}_{label}"
        cfg = load_settings(
            profile_override=profile,
            cuda_checker=(lambda e=encoder: e == "h264_nvenc"),
        )
        # Override preset/encoder/short_edge cleanly via dataclass replace.
        from dataclasses import replace

        cfg = replace(
            cfg,
            encoder=encoder,
            preset=preset,
            short_edge=edge,
            crf=23 if encoder == "h264_nvenc" else 27,
        )
        out_w, out_h = cfg.target_dimensions(ratio)

        reframe_plan = plan_reframe(
            media_path=src,
            start=float(clip["start"]),
            end=float(clip["end"]),
            ratio=ratio,
            video_id=run_vid,
            clip_index=1,
            settings=cfg,
            jobs_dir=bench_root,
            fallback="center",
            force=True,
        )
        sub_res = generate_subtitles(
            transcript=transcript,
            clip_start=float(clip["start"]),
            clip_end=float(clip["end"]),
            ratio=ratio,
            video_id=run_vid,
            clip_index=1,
            settings=cfg,
            jobs_dir=bench_root,
            force=True,
        )
        render_clip(
            input_media=src,
            seek_start=float(clip["start"]),
            duration=float(clip["end"]) - float(clip["start"]),
            reframe_plan=reframe_plan,
            settings=cfg,
            ass_path=sub_res["ass_path"],
            video_id=run_vid,
            clip_index=1,
            ratio=ratio,
            jobs_dir=bench_root,
            force=True,
        )

        run_stages = load_timings(run_vid, jobs_dir=bench_root).get("stages", {})
        reframe_s = float(run_stages.get("reframe_clip1", {}).get("wall_seconds", 0.0))
        subtitles_s = float(run_stages.get("subtitles_clip1", {}).get("wall_seconds", 0.0))
        render_s = float(run_stages.get("render_clip1", {}).get("wall_seconds", 0.0))
        total_s = round(ingest_s + shortlist_s + reframe_s + subtitles_s + render_s, 4)

        rows.append(
            {
                "label": label,
                "encoder": encoder,
                "preset": preset,
                "resolution": f"{out_w}x{out_h}",
                "ingest_s": round(ingest_s, 3),
                "shortlist_s": round(shortlist_s, 3),
                "reframe_s": round(reframe_s, 3),
                "subtitles_s": round(subtitles_s, 3),
                "render_s": round(render_s, 3),
                "total_s": round(total_s, 3),
            }
        )

    table_md = format_benchmark_table(rows)
    (bench_root / "benchmark_table.md").write_text(table_md + "\n", encoding="utf-8")
    (bench_root / "benchmark_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return {"rows": rows, "markdown": table_md, "jobs_dir": str(bench_root.resolve())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark presets (ultrafast/veryfast/faster) at 720p vs 1080p.")
    parser.add_argument("--file", help="Optional input video file (default: generate synthetic 10-min video)")
    parser.add_argument("--duration", type=int, default=600, help="Synthetic video duration in seconds (default: 600)")
    parser.add_argument("--presets", default="ultrafast,veryfast,faster")
    parser.add_argument("--edges", default="720,1080")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--jobs-dir", default="jobs_bench")
    args = parser.parse_args(argv)

    presets = tuple(p.strip() for p in args.presets.split(",") if p.strip())
    edges = tuple(int(e.strip()) for e in args.edges.split(",") if e.strip())

    result = run_benchmark(
        video_path=Path(args.file) if args.file else None,
        duration_sec=args.duration,
        presets=presets,
        short_edges=edges,
        include_gpu=not args.no_gpu,
        jobs_dir=args.jobs_dir,
    )
    print(result["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

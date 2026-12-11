"""Command-line entry point for shorts_gen."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shorts_gen.app.config import ASPECT_RATIO_FACTORS, load_settings  # noqa: E402
from shorts_gen.app.pipeline import run_pipeline, run_split_pipeline  # noqa: E402


def parse_count(raw: str) -> int | str:
    """Parse --count as 'auto' or positive integer."""
    val = raw.strip().lower()
    if val == "auto":
        return "auto"
    n = int(val)
    if n < 1:
        raise argparse.ArgumentTypeError("--count must be >= 1 or 'auto'")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate viral highlights or continuous fixed-length social clips.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="YouTube video URL")
    src.add_argument("--file", help="Path to local video file")
    parser.add_argument(
        "--mode",
        choices=("highlights", "split"),
        default="highlights",
        help="Clipping mode: 'highlights' (AI best moments) or 'split' (continuous fixed-length parts)",
    )
    parser.add_argument("--count", type=parse_count, default="auto", help="Number of clips or 'auto' (highlights mode)")
    parser.add_argument(
        "--segment-seconds",
        type=float,
        default=30.0,
        help="Seconds per continuous part in 'split' mode (default: 30)",
    )
    parser.add_argument(
        "--no-remainder",
        action="store_true",
        help="Drop trailing shorter clip in 'split' mode",
    )
    parser.add_argument(
        "--subtitles",
        action="store_true",
        help="Generate and burn subtitles in 'split' mode",
    )
    parser.add_argument(
        "--ratio",
        choices=("original", *ASPECT_RATIO_FACTORS.keys()),
        default=None,
        help="Target aspect ratio (default: '9:16' for highlights, 'original' for split)",
    )
    parser.add_argument(
        "--profile",
        choices=("gpu_local", "cpu_fast"),
        default=None,
        help="Runtime profile override",
    )
    parser.add_argument(
        "--fallback",
        choices=("blur_letterbox", "center"),
        default="blur_letterbox",
        help="Reframe fallback when no face is detected",
    )
    parser.add_argument("--no-highlight", action="store_true", help="Disable active-word subtitle highlight")
    parser.add_argument("--jobs-dir", default=None, help="Output jobs directory")
    parser.add_argument("--force", action="store_true", help="Ignore stage caches and recompute")
    parser.add_argument("--json", action="store_true", help="Print full result as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings(profile_override=args.profile)

    if args.mode == "split":
        ratio = args.ratio or "original"
        result = run_split_pipeline(
            url=args.url,
            file_path=args.file,
            segment_seconds=args.segment_seconds,
            ratio=ratio,
            include_remainder=not args.no_remainder,
            subtitles=args.subtitles,
            highlight=not args.no_highlight,
            fallback=args.fallback,
            settings=settings,
            jobs_dir=args.jobs_dir,
            force=args.force,
        )
    else:
        ratio = args.ratio or "9:16"
        if ratio == "original":
            parser.error("--ratio original is only supported with --mode split")
        result = run_pipeline(
            url=args.url,
            file_path=args.file,
            count=args.count,
            ratio=ratio,
            highlight=not args.no_highlight,
            fallback=args.fallback,
            settings=settings,
            jobs_dir=args.jobs_dir,
            force=args.force,
        )

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"Video ID: {result['video_id']} | Profile: {result['profile']} ({result['encoder']})")
    print(f"Generated {result['clip_count']} clip(s) at {result['ratio']}:")
    for clip in result["clips"]:
        print(
            f"  #{clip['rank']}: [{clip['start']:.2f}s - {clip['end']:.2f}s] "
            f"score={clip['score']} ({clip['reason']}) -> {clip['output_path']}"
        )
    print(f"ZIP archive: {result['zip_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

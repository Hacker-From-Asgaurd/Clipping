"""Stage 9: Gradio UI for shorts_gen (YouTube URL / upload, count, ratio, ZIP download)."""

from __future__ import annotations

import html
import inspect
import os
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from shorts_gen.app.cancel import CancelController, JobCancelledError
from shorts_gen.app.config import ASPECT_RATIO_FACTORS, load_settings
from shorts_gen.app.pipeline import run_pipeline, run_split_pipeline


def _parse_ui_count(mode: str, custom_n: float | int) -> int | str:
    if mode == "Auto":
        return "auto"
    return max(1, int(custom_n))


def format_ui_outputs(result: dict[str, Any]) -> tuple[dict[str, Any], str, list[str], str | None]:
    """Format pipeline result into Gradio warning banner, summary markdown, clips, and ZIP."""
    clip_count = int(result.get("clip_count", 0))
    if clip_count == 0:
        banner = (
            "> **Warning:** 0 clips were generated. Try lowering the score threshold, "
            "switching to **Fixed N**, or changing `WHISPER_MODEL`."
        )
        return (
            gr.update(value=banner, visible=True),
            "### No clips generated (`clip_count = 0`)",
            [],
            None,
        )

    is_low_conf = bool(result.get("low_confidence")) or any(
        bool(c.get("low_confidence")) for c in result.get("clips") or []
    )
    if is_low_conf:
        banner_update = gr.update(
            value=(
                "> **Low confidence:** No segments met the auto score threshold; "
                "showing the top fallback clip(s)."
            ),
            visible=True,
        )
    else:
        banner_update = gr.update(value="", visible=False)

    if result.get("mode") == "split":
        seg_sec = float(result.get("segment_seconds") or 30.0)
        seg_lbl = f"{int(round(seg_sec))}s" if abs(seg_sec - round(seg_sec)) < 1e-6 else f"{seg_sec:.1f}s"
        lines = [
            f"### Split into {clip_count} continuous part(s) (`{seg_lbl}` each | `{result['ratio']}` | `{result['profile']}` / `{result['encoder']}`)",
            "",
        ]
        clip_files = []
        for clip in result.get("clips") or []:
            clip_files.append(clip["output_path"])
            lines.append(
                f"- **Part #{clip['rank']}** (`{clip['start']:.1f}s – {clip['end']:.1f}s`, "
                f"`{clip['duration']:.1f}s`)"
            )
        return gr.update(value="", visible=False), "\n".join(lines), clip_files, result.get("zip_path")

    lines = [
        f"### Generated {clip_count} clip(s) (`{result['ratio']}` | `{result['profile']}` / `{result['encoder']}`)",
        f"**Total pipeline time:** `{result.get('timings', {}).get('total_seconds', 0.0):.2f}s`",
        "",
    ]
    clip_files: list[str] = []
    for clip in result.get("clips") or []:
        clip_files.append(clip["output_path"])
        lc_tag = " **[low confidence]**" if clip.get("low_confidence") else ""
        lines.append(
            f"- **Clip #{clip['rank']}**{lc_tag} (`{clip['start']:.1f}s – {clip['end']:.1f}s`, "
            f"score `{clip['score']}`): {clip['reason']}"
        )
    return banner_update, "\n".join(lines), clip_files, result.get("zip_path")


def _supports_kwarg(fn: Callable[..., Any], name: str) -> bool:
    sig = inspect.signature(fn)
    if name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def build_gradio_blocks(
    jobs_dir: Path | str | None = None,
    runner_fn: Callable[..., dict[str, Any]] = run_pipeline,
    split_runner_fn: Callable[..., dict[str, Any]] = run_split_pipeline,
    cancel_controller: CancelController | None = None,
) -> gr.Blocks:
    """Create the Gradio Blocks interface with Viral Highlights & Continuous Split modes."""
    default_cfg = load_settings()
    controller = cancel_controller or CancelController()

    def _run_cancellable(target_fn: Callable[..., dict[str, Any]], **kwargs: Any):
        token = controller.begin()
        if _supports_kwarg(target_fn, "cancel_token"):
            kwargs["cancel_token"] = token
        try:
            result = target_fn(**kwargs)
        except JobCancelledError:
            return (
                gr.update(value="> **Cancelled:** Job stopped. You can start a new video now.", visible=True),
                "### Cancelled",
                [],
                None,
            )
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            return (
                gr.update(value=f"> **Warning:** {exc}", visible=True),
                "### Generation failed",
                [],
                None,
            )
        finally:
            controller.finish(token)

        return format_ui_outputs(result)

    def generate_handler(
        url: str,
        uploaded_file: str | None,
        count_mode: str,
        custom_count: int,
        ratio: str,
        profile: str,
        highlight: bool,
        fallback: str,
    ) -> tuple[dict[str, Any], str, list[str], str | None]:
        clean_url = (url or "").strip() or None
        file_path = uploaded_file or None
        if not clean_url and not file_path:
            raise gr.Error("Provide a YouTube URL or upload a video file.")

        cfg = load_settings(profile_override=profile)
        return _run_cancellable(
            runner_fn,
            url=clean_url,
            file_path=file_path,
            count=_parse_ui_count(count_mode, custom_count),
            ratio=ratio,
            highlight=highlight,
            fallback=fallback,
            settings=cfg,
            jobs_dir=jobs_dir,
        )

    def split_handler(
        url: str,
        uploaded_file: str | None,
        segment_seconds: float,
        ratio: str,
        profile: str,
        include_remainder: bool,
        subtitles: bool,
        highlight: bool,
        fallback: str,
    ) -> tuple[dict[str, Any], str, list[str], str | None]:
        clean_url = (url or "").strip() or None
        file_path = uploaded_file or None
        if not clean_url and not file_path:
            raise gr.Error("Provide a YouTube URL or upload a video file.")

        cfg = load_settings(profile_override=profile)
        norm_ratio = "original" if (ratio or "").strip().lower().startswith("original") else ratio
        return _run_cancellable(
            split_runner_fn,
            url=clean_url,
            file_path=file_path,
            segment_seconds=max(1.0, float(segment_seconds)),
            ratio=norm_ratio,
            include_remainder=bool(include_remainder),
            subtitles=bool(subtitles),
            highlight=bool(highlight),
            fallback=fallback,
            settings=cfg,
            jobs_dir=jobs_dir,
        )

    def _apply_duration_preset(preset: str):
        mapping = {"15s": 15, "30s": 30, "45s": 45, "60s": 60, "90s": 90}
        if preset in mapping:
            return mapping[preset]
        return gr.update()

    def stop_handler() -> tuple[dict[str, Any], str]:
        stopped = controller.cancel()
        msg = (
            "> **Cancelled:** Stopping active job (`yt-dlp`/`ffmpeg`/Whisper). You can start a new video now."
            if stopped
            else "> **Idle:** No job is currently running."
        )
        return gr.update(value=msg, visible=True), "### Stopped" if stopped else "Ready."

    def _format_session_banner(username: str | None) -> str:
        label = html.escape(username or "Studio user")
        return (
            f'<div style="text-align:right;padding-top:10px;font-size:0.9rem;">'
            f'Signed in as <strong>{label}</strong> &nbsp;·&nbsp; '
            f'<a href="/logout" style="color:#f87171;font-weight:600;text-decoration:none;">Sign out</a>'
            f"</div>"
        )

    def _on_load(request: gr.Request | None = None) -> str:
        username = getattr(request, "username", None) if request is not None else None
        return _format_session_banner(username)

    with gr.Blocks(title="shorts_gen — AI Video Clipper") as demo:
        with gr.Row():
            with gr.Column(scale=4):
                gr.Markdown("# `shorts_gen` — Multi-Clip Shorts Generator")
            with gr.Column(scale=2):
                account_md = gr.Markdown(_format_session_banner(None))
        gr.Markdown("Choose how you want to clip your video below:")

        with gr.Tabs():
            with gr.Tab("1. Viral Highlights (Most Viewed & Best Parts)"):
                gr.Markdown(
                    "AI detects the highest-engagement / most-viewed moments, reframes faces vertically, and adds word-highlighted captions."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        url_input = gr.Textbox(label="YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
                        file_input = gr.File(label="Or Upload Video File", type="filepath")
                        count_mode = gr.Radio(["Auto", "Fixed N"], value="Auto", label="Clip Count Mode")
                        custom_count = gr.Slider(1, 10, value=3, step=1, label="Fixed Clip Count (when Fixed N)")
                        ratio_input = gr.Radio(
                            list(ASPECT_RATIO_FACTORS.keys()),
                            value="9:16",
                            label="Target Aspect Ratio",
                        )
                        profile_input = gr.Radio(
                            ["gpu_local", "cpu_fast"],
                            value=default_cfg.profile,
                            label="Execution Profile",
                        )
                        highlight_input = gr.Checkbox(value=True, label="Active-Word Subtitle Highlight")
                        fallback_input = gr.Radio(
                            ["blur_letterbox", "center"],
                            value="blur_letterbox",
                            label="No-Face Reframe Fallback",
                        )
                        with gr.Row():
                            run_btn = gr.Button("Generate Shorts", variant="primary")
                            stop_btn = gr.Button("Stop / Cancel", variant="stop")

                    with gr.Column(scale=1):
                        warning_banner = gr.Markdown("", visible=False)
                        summary_md = gr.Markdown("Ready.")
                        clips_output = gr.File(label="Generated Clips (MP4)", file_count="multiple")
                        zip_output = gr.File(label="Download All Clips (ZIP)")

            with gr.Tab("2. Continuous Split (Equal-Time Parts)"):
                gr.Markdown(
                    "Divide a full video or YouTube link into continuous back-to-back parts of your chosen duration (e.g., every 30 seconds) ready for social media."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        split_url_input = gr.Textbox(label="YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
                        split_file_input = gr.File(label="Or Upload Video File", type="filepath")
                        duration_preset = gr.Radio(
                            ["15s", "30s", "45s", "60s", "90s", "Custom"],
                            value="30s",
                            label="Clip Duration Preset",
                        )
                        segment_seconds_input = gr.Slider(
                            5,
                            180,
                            value=30,
                            step=1,
                            label="Clip Duration (seconds per part)",
                        )
                        split_ratio_input = gr.Radio(
                            ["Original", *ASPECT_RATIO_FACTORS.keys()],
                            value="Original",
                            label="Target Aspect Ratio",
                        )
                        split_profile_input = gr.Radio(
                            ["gpu_local", "cpu_fast"],
                            value=default_cfg.profile,
                            label="Execution Profile",
                        )
                        include_remainder_input = gr.Checkbox(
                            value=True,
                            label="Include final shorter part (if video isn't an exact multiple)",
                        )
                        split_subtitles_input = gr.Checkbox(
                            value=False,
                            label="Add Word-Highlighted Subtitles (slower — runs Whisper ASR)",
                        )
                        split_highlight_input = gr.Checkbox(
                            value=True,
                            label="Highlight Active Word (when Subtitles enabled)",
                        )
                        split_fallback_input = gr.Radio(
                            ["blur_letterbox", "center"],
                            value="blur_letterbox",
                            label="No-Face Reframe Fallback (for 9:16 / 4:5 / 1:1 / 16:9)",
                        )
                        with gr.Row():
                            split_run_btn = gr.Button("Split Into Continuous Clips", variant="primary")
                            split_stop_btn = gr.Button("Stop / Cancel", variant="stop")

                    with gr.Column(scale=1):
                        split_warning_banner = gr.Markdown("", visible=False)
                        split_summary_md = gr.Markdown("Ready.")
                        split_clips_output = gr.File(label="Continuous Parts (MP4)", file_count="multiple")
                        split_zip_output = gr.File(label="Download All Parts (ZIP)")

        duration_preset.change(
            fn=_apply_duration_preset,
            inputs=[duration_preset],
            outputs=[segment_seconds_input],
            queue=False,
        )

        run_event = run_btn.click(
            fn=generate_handler,
            inputs=[
                url_input,
                file_input,
                count_mode,
                custom_count,
                ratio_input,
                profile_input,
                highlight_input,
                fallback_input,
            ],
            outputs=[warning_banner, summary_md, clips_output, zip_output],
        )
        split_event = split_run_btn.click(
            fn=split_handler,
            inputs=[
                split_url_input,
                split_file_input,
                segment_seconds_input,
                split_ratio_input,
                split_profile_input,
                include_remainder_input,
                split_subtitles_input,
                split_highlight_input,
                split_fallback_input,
            ],
            outputs=[split_warning_banner, split_summary_md, split_clips_output, split_zip_output],
        )
        stop_btn.click(
            fn=stop_handler,
            inputs=None,
            outputs=[warning_banner, summary_md],
            cancels=[run_event, split_event],
            queue=False,
        )
        split_stop_btn.click(
            fn=stop_handler,
            inputs=None,
            outputs=[split_warning_banner, split_summary_md],
            cancels=[run_event, split_event],
            queue=False,
        )
        demo.load(_on_load, inputs=None, outputs=[account_md], queue=False)

    demo._cancel_controller = controller  # type: ignore[attr-defined]
    demo._stop_handler = stop_handler  # type: ignore[attr-defined]
    demo._split_handler = split_handler  # type: ignore[attr-defined]
    return demo


def main() -> None:
    password = os.getenv("APP_PASSWORD") or os.getenv("SHORTS_PASSWORD") or "shortsgen"
    port = int(os.getenv("PORT", "7860"))
    demo = build_gradio_blocks()
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        auth=("admin", password),
        auth_message="Enter shorts_gen password",
    )


if __name__ == "__main__":
    main()

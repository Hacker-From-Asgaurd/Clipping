"""Stage 9: Gradio UI for shorts_gen (YouTube URL / upload, count, ratio, ZIP download)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from shorts_gen.app.config import ASPECT_RATIO_FACTORS, load_settings
from shorts_gen.app.pipeline import run_pipeline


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


def build_gradio_blocks(
    jobs_dir: Path | str | None = None,
    runner_fn: Callable[..., dict[str, Any]] = run_pipeline,
) -> gr.Blocks:
    """Create the Gradio Blocks interface (compatible with Gradio 6.x)."""
    default_cfg = load_settings()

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
        resolved_count = _parse_ui_count(count_mode, custom_count)

        try:
            result = runner_fn(
                url=clean_url,
                file_path=file_path,
                count=resolved_count,
                ratio=ratio,
                highlight=highlight,
                fallback=fallback,
                settings=cfg,
                jobs_dir=jobs_dir,
            )
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            return (
                gr.update(value=f"> **Warning:** {exc}", visible=True),
                "### Generation failed",
                [],
                None,
            )

        return format_ui_outputs(result)

    with gr.Blocks(title="shorts_gen — AI Video Clipper") as demo:
        gr.Markdown("# `shorts_gen` — Multi-Clip Shorts Generator")
        gr.Markdown(
            "Paste a YouTube link or upload a video file to extract top moments with word-highlighted captions."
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
                run_btn = gr.Button("Generate Shorts", variant="primary")

            with gr.Column(scale=1):
                warning_banner = gr.Markdown("", visible=False)
                summary_md = gr.Markdown("Ready.")
                clips_output = gr.File(label="Generated Clips (MP4)", file_count="multiple")
                zip_output = gr.File(label="Download All Clips (ZIP)")

        run_btn.click(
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

---
title: shorts_gen Studio
emoji: 🎬
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# `shorts_gen` — GPU-Accelerated Multi-Clip Shorts Generator

Convert YouTube links or uploaded videos into short-form vertical, square, or landscape clips (`9:16`, `4:5`, `1:1`, `16:9`) with word-highlighted ASS subtitles and face-tracked reframing.

## Features
- **Dual Runtime Profiles:**
  - `gpu_local`: `faster-whisper` (`distil-large-v3`, `int8_float16`, CUDA) + `h264_nvenc` + local Ollama or Gemini API.
  - `cpu_fast`: YouTube word-timed `json3` captions → hosted Whisper API → `faster-whisper` `small` (`int8`) + Gemini API + `720p` `libx264 -preset veryfast`.
- **8-Stage Cached Pipeline:** Ingest (`yt-dlp` + heatmap) → Transcribe → Shortlist → LLM Score → Select (NMS + sentence-boundary snap) → Reframe (YuNet face tracking + EMA smoothing + blur-letterbox fallback) → ASS Subtitles → Single-pass FFmpeg Render.
- **CLI, FastAPI Queue & Gradio UI:** Password-protected web app with ZIP download and single-worker job queue.

## Quick Start
```bash
python -m venv .venv
# Activate .venv, install CUDA PyTorch (optional for GPU), then:
pip install -r shorts_gen/requirements.txt
cp .env.example .env

# Run CLI
python shorts_gen/cli.py --url "https://www.youtube.com/watch?v=VIDEO_ID" --count auto --ratio 9:16

# Run Web UI + API
uvicorn shorts_gen.app.api:app --host 127.0.0.1 --port 7860
```

See [PLAN.md](PLAN.md) and [DEPLOY.md](DEPLOY.md) for architecture details and free deployment guides (Cloudflare Tunnel & Hugging Face Spaces).

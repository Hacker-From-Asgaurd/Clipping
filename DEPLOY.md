# `shorts_gen` Deployment Guide

## Option A: Free Personal GPU Hosting (RTX 4050 + Cloudflare Tunnel)
Best for daily personal use: full CUDA `faster-whisper` + `h264_nvenc` speed, zero cloud GPU cost, and home IP (avoids YouTube datacenter blocks).

### A1. Run Directly from `.venv` (Windows)
1. Set a strong password and optional API key in PowerShell:
   ```powershell
   $env:PROFILE = "gpu_local"
   $env:APP_PASSWORD = "your-strong-password"
   # Choose Gemini API (0 VRAM) or local Ollama (3B Q4 fits 6 GB VRAM):
   $env:LLM_BACKEND = "gemini"
   $env:GEMINI_API_KEY = "your-gemini-api-key"
   # OR for 100% offline Ollama:
   # $env:LLM_BACKEND = "ollama"
   # $env:OLLAMA_MODEL = "qwen2.5:3b"
   ```
2. Start the FastAPI + Gradio server on port `7860`:
   ```powershell
   .venv\Scripts\python.exe -m uvicorn shorts_gen.app.api:app --host 127.0.0.1 --port 7860
   ```
3. Expose it securely with a **free Cloudflare Quick Tunnel** (no port forwarding needed):
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:7860
   ```
   Open the generated `https://*.trycloudflare.com` URL from anywhere and sign in with username `admin` and `$env:APP_PASSWORD`.

### A2. Run with Docker + NVIDIA Container Toolkit
```bash
cd shorts_gen
docker compose up --build
```
Verify GPU access:
```bash
docker run --rm --gpus all shorts_gen:gpu python shorts_gen/check_env.py
```

---

## Option B: Free Always-On Cloud (Hugging Face Spaces, CPU)
Good for 24/7 availability when your PC is off. Uses `Dockerfile.cpu` (`PROFILE=cpu_fast`, 720p `libx264 -preset veryfast`).

1. Create a new Space on Hugging Face with **SDK: Docker** (Blank template).
2. Push this repo with `shorts_gen/Dockerfile.cpu` renamed/referenced as `Dockerfile` at the Space root (or `app_port: 7860` in `README.md` YAML header).
3. In Space **Settings → Variables and secrets**, set:
   - `PROFILE=cpu_fast`
   - `APP_PASSWORD=<your-password>`
   - `GEMINI_API_KEY=<your-free-tier-gemini-key>`
   - `GROQ_API_KEY=<optional-groq-whisper-key>` (for fast hosted ASR when YouTube captions lack word timings)
4. Tip: On cloud hosts, if YouTube challenges datacenter IPs, upload the video file directly in the Gradio UI.

---

## Option C: CLI Quick Usage
```powershell
# YouTube link, auto clip count, 9:16 vertical Shorts
.venv\Scripts\python.exe shorts_gen\cli.py --url "https://www.youtube.com/watch?v=VIDEO_ID" --count auto --ratio 9:16

# Local file, 5 clips for Instagram Feed (4:5)
.venv\Scripts\python.exe shorts_gen\cli.py --file path\to\video.mp4 --count 5 --ratio 4:5
```

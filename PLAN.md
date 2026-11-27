# `shorts_gen` Implementation Plan (Tuned for RTX 4050 6 GB + Free Deployment)

## 1. Hardware & Deployment Reality
- **Detected Local GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (~6 GB VRAM)
- **Local FFmpeg:** FFmpeg 9.0 with `h264_nvenc`, `cuvid`, and `libass` enabled
- **Free GPU Deployment:** No free cloud platform provides an always-on 24/7 GPU.
  - **Best Free GPU Option (Daily Use):** Run `PROFILE=gpu_local` on your RTX 4050 PC (`.venv` or Docker) and expose the Gradio/FastAPI UI over a **free Cloudflare Tunnel** with password auth.
  - **Free On-Demand Cloud GPU:** Run the notebook/Docker target on **Google Colab** or **Kaggle** (T4 GPU) when your PC is off.
  - **Free Always-On Cloud (CPU):** Deploy `PROFILE=cpu_fast` to **Hugging Face Spaces (free CPU, port 7860)** using YouTube captions / Groq Whisper API + Gemini API + `libx264 -preset veryfast` at 720p, with file upload support to avoid YouTube datacenter IP blocks.

---

## 2. Master Brief & Hard Rules
- **Input:** YouTube URL or uploaded video file, `--count N|auto`, `--ratio 9:16|4:5|1:1|16:9`.
- **Output:** `N` captioned, reframed short clips + `jobs/<video_id>/timings.json`.
- **Caching:** Every stage reads/writes JSON in `jobs/<video_id>/`; re-runs with different `--count` or `--ratio` skip finished analysis stages.
- **Config:** Env-driven (`config.py`) supporting `PROFILE=gpu_local|cpu_fast`, `ASR_BACKEND`, `LLM_BACKEND`, `ENCODER`, `DEVICE`, `RESOLUTION`, `PRESET`, with automatic CPU fallback when CUDA is unavailable.
- **6 GB VRAM Budget Rules (`gpu_local`):**
  - Load models **sequentially**, never concurrently (`faster-whisper` -> unload & `torch.cuda.empty_cache()` -> LLM).
  - Use `distil-large-v3` with `int8_float16` for Whisper (~2–3 GB VRAM).
  - For LLM scoring, use a **3B–4B Q4** Ollama model (e.g. `qwen2.5:3b`) or **Gemini API** (`LLM_BACKEND=gemini`) so models never spill out of 6 GB VRAM.
  - Limit parallel NVENC encodes to `1–2` workers.

---

## 3. Dual-Profile Architecture

| Stage | Module | `gpu_local` (RTX 4050 6 GB) | `cpu_fast` (Free CPU Cloud) |
|---|---|---|---|
| Ingest | `ingest.py` | `yt-dlp` (360p analysis + range fetch) or upload | Upload preferred; `yt-dlp` optional |
| Transcribe | `transcribe.py` | `faster-whisper` `distil-large-v3` (`cuda`, `int8_float16`) | Captions `json3` -> hosted ASR -> `faster-whisper` `small` (`int8`) |
| Shortlist | `shortlist.py` | Heatmap + speech rate + `?/!` + audio RMS | Same |
| Score | `score.py` | Ollama (`qwen2.5:3b`) or Gemini API (single strict JSON call) | Gemini API (single strict JSON call) |
| Select | `select.py` | Top-`N` or `auto` (`S >= 0.6`, cap `ceil(min/5)`), 10 s NMS, sentence snap | Same |
| Reframe | `reframe.py` | 2–3 fps face tracking (OpenCV YuNet/Haar), EMA smoothing, blur/center fallback | Same |
| Subtitles | `subtitles.py` | ASS captions, 2-line max, safe margins, active-word highlight | Same |
| Render | `render.py` | Single ffmpeg pass: `-hwaccel cuda`, `h264_nvenc`, 1080p short-edge | Single ffmpeg pass: `libx264 -preset veryfast -crf 27`, 720p short-edge |
| Serve | `pipeline.py`, `cli.py`, `api.py`, `ui.py` | CLI + FastAPI queue + password auth + Gradio UI | Same |

---

## 4. Scoring & Selection Rules
- Window size: `15–45 s`, stride: `5 s`
- Score formula:
  $$S = 0.30 \cdot H + 0.40 \cdot L + 0.15 \cdot A + 0.15 \cdot K$$
  (renormalized automatically when heatmap `H` is unavailable)
- Non-maximum suppression: minimum `10 s` gap between selected clips
- `auto` count: all clips with $S \ge 0.6$, capped at $\lceil \text{duration\_min} / 5 \rceil$
- Boundaries snapped to Whisper word sentence endings and clamped to `[15, 45]` s

---

## 5. Build Phases & Acceptance Tests

| Phase | Scope | Acceptance Test |
|---|---|---|
| **0. Scaffold** | `requirements.txt`, `config.py`, `timing.py`, `check_env.py`, pytest suite | `pytest` passes; `check_env.py` reports both profiles |
| **1. Ingest** | `ingest.py`: `from_url()`, `from_upload()`, `fetch_range()` | Range clip matches requested duration within ±1 s |
| **2. Transcribe** | `transcribe.py`: `captions` -> `hosted_asr` -> `faster_whisper`, unified word schema | All 3 paths emit identical schema |
| **3. Shortlist** | `shortlist.py`: sliding windows, heatmap, speech rate, `?/!` density, ffmpeg RMS | Mock transcript unit test passes |
| **4. Score** | `score.py`: pluggable `OllamaBackend` / `GeminiBackend`, strict JSON + 1 retry | Mocked backend test + retry on bad JSON pass |
| **5. Select** | `select.py`: top-N / auto, 10 s NMS, sentence snap, duration clamp | Zero overlaps; all clips in `[15, 45]` s |
| **6. Reframe** | `reframe.py`: 4 aspect ratios, 2–3 fps face detect, EMA smooth, ffmpeg crop expr, blur fallback | Smooth crop on face clip; fallback on no-face clip |
| **7. Subtitles** | `subtitles.py`: ASS generator, 2-line max, safe margins, word highlight | Synced captions verified on sample clips |
| **8. Render** | `render.py`: single-pass ffmpeg (input `-ss`, crop, scale, ASS, NVENC/x264) | Output plays with A/V sync |
| **9. Orchestrate & Serve** | `pipeline.py`, `cli.py`, `api.py` (queue + auth + cleanup), `ui.py` (Gradio + ZIP) | End-to-end run produces N clips; unauth rejected |
| **10. Benchmark & Deploy** | `benchmark.py`, `Dockerfile` (CUDA), `Dockerfile.cpu` (HF Spaces 7860), `docker-compose.yml`, `DEPLOY.md` | Both images build; benchmark table generated |

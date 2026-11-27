"""Stage 4: Pluggable LLM scoring (Ollama / Gemini) and composite S calculation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from shorts_gen.app.config import ScoringWeights, Settings, load_settings
from shorts_gen.app.timing import stage_timer


class LLMClipScore(BaseModel):
    """Single scored candidate returned by the LLM."""

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    score: float = Field(ge=0.0, le=10.0)
    reason: str = Field(min_length=1)


class LLMScoreEnvelope(BaseModel):
    """Strict JSON envelope returned by the LLM over shortlisted windows."""

    clips: list[LLMClipScore] = Field(min_length=1)


class LLMBackend(Protocol):
    """Interface for pluggable LLM scoring backends."""

    name: str

    def generate(self, prompt: str) -> str:
        """Send a prompt and return raw model text expected to be JSON."""
        ...


class OllamaBackend:
    """Local Ollama chat backend using JSON mode."""

    name = "ollama"

    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: str = "http://127.0.0.1:11434",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._http_client = http_client

    def generate(self, prompt: str) -> str:
        own_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=120.0)
        try:
            resp = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You score short-form video clips. Output valid JSON only.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.1},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["message"]["content"])
        finally:
            if own_client:
                client.close()


class GeminiBackend:
    """Google Gemini API backend using structured JSON output.

    API verified against installed `google.genai.models.Models.generate_content`
    (`google/genai/models.py`) and `google.genai.types.GenerateContentConfig`.
    """

    name = "gemini"
    _FALLBACK_MODELS = (
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
    )

    def __init__(
        self,
        model: str = "gemini-3.1-flash-lite",
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY for GeminiBackend.")
        from google import genai

        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate(self, prompt: str) -> str:
        from google.genai import types

        client = self._get_client()
        candidates = [self.model]
        if os.getenv("GEMINI_MODEL") is None:
            for alt in self._FALLBACK_MODELS:
                if alt not in candidates:
                    candidates.append(alt)

        last_exc: Exception | None = None
        for model_name in candidates:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=LLMScoreEnvelope,
                        temperature=0.1,
                    ),
                )
                text = getattr(response, "text", None)
                if not text:
                    raise RuntimeError("Gemini returned an empty response.")
                return str(text)
            except Exception as exc:
                msg = str(exc)
                if any(code in msg for code in ("404", "NOT_FOUND", "503", "UNAVAILABLE")):
                    last_exc = exc
                    continue
                raise

        raise RuntimeError(f"All Gemini models failed: {last_exc}")


def build_llm_backend(settings: Settings) -> LLMBackend:
    """Instantiate the configured LLM backend from settings."""
    backend = settings.llm_backend.strip().lower()
    if backend == "ollama":
        return OllamaBackend(model=settings.ollama_model, base_url=settings.ollama_base_url)
    if backend == "gemini":
        return GeminiBackend(model=settings.gemini_model)
    raise ValueError(f"Unsupported LLM_BACKEND '{settings.llm_backend}'. Expected 'ollama' or 'gemini'.")


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def _build_scoring_prompt(candidates: list[dict[str, Any]]) -> str:
    items = [
        {
            "start": c["start"],
            "end": c["end"],
            "text": c.get("text", ""),
        }
        for c in candidates
    ]
    return (
        "Score each candidate video clip from 0.0 to 10.0 for short-form virality "
        "(humor/comedy, hook strength, self-contained story, and emotional peak).\n"
        "Return ONLY a strict JSON object matching this exact schema:\n"
        '{"clips": [{"start": <float>, "end": <float>, "score": <float 0-10>, "reason": "<short string>"}]}\n'
        "Include one entry for every candidate below using its exact start and end values.\n\n"
        f"CANDIDATES:\n{json.dumps(items, ensure_ascii=False)}"
    )


def parse_llm_scores(raw_text: str) -> list[LLMClipScore]:
    """Parse and validate raw LLM JSON text against LLMScoreEnvelope."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()

    parsed = json.loads(cleaned)
    if isinstance(parsed, list):
        parsed = {"clips": parsed}
    envelope = LLMScoreEnvelope.model_validate(parsed)
    for clip in envelope.clips:
        if clip.end <= clip.start:
            raise ValueError(f"Clip end ({clip.end}) must be greater than start ({clip.start}).")
    return envelope.clips


def compute_composite_score(
    heatmap: float,
    llm_score_0_10: float,
    audio_norm: float,
    completeness: float,
    has_heatmap: bool,
    weights: ScoringWeights,
) -> float:
    """Compute S = w1*H + w2*L + w3*A + w4*K, renormalizing when H is unavailable."""
    h = max(0.0, min(1.0, float(heatmap)))
    l_val = max(0.0, min(1.0, float(llm_score_0_10) / 10.0))
    a = max(0.0, min(1.0, float(audio_norm)))
    k = max(0.0, min(1.0, float(completeness)))

    if has_heatmap:
        total_w = weights.heatmap + weights.llm + weights.audio + weights.completeness
        raw = (
            weights.heatmap * h
            + weights.llm * l_val
            + weights.audio * a
            + weights.completeness * k
        ) / max(1e-9, total_w)
    else:
        rem_w = weights.llm + weights.audio + weights.completeness
        raw = (
            weights.llm * l_val
            + weights.audio * a
            + weights.completeness * k
        ) / max(1e-9, rem_w)

    return round(max(0.0, min(1.0, raw)), 4)


def _match_candidate(
    llm_item: LLMClipScore,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Find the shortlisted candidate matching an LLM-scored {start, end} window."""
    for cand in candidates:
        if abs(float(cand["start"]) - llm_item.start) < 0.25 and abs(float(cand["end"]) - llm_item.end) < 0.25:
            return cand
    target_mid = (llm_item.start + llm_item.end) / 2.0
    return min(candidates, key=lambda c: abs(((float(c["start"]) + float(c["end"])) / 2.0) - target_mid))


def score_candidates(
    shortlist_result: dict[str, Any],
    settings: Settings | None = None,
    backend: LLMBackend | None = None,
    jobs_dir: Path | str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run single-call LLM scoring over shortlisted windows with 1 retry on parse failure."""
    cfg = settings or load_settings()
    base_jobs = Path(jobs_dir) if jobs_dir is not None else cfg.jobs_dir
    video_id = str(shortlist_result["video_id"])
    job_dir = base_jobs / video_id
    scores_path = job_dir / "scores.json"

    if not force and scores_path.exists():
        return json.loads(scores_path.read_text(encoding="utf-8"))

    candidates = shortlist_result.get("candidates") or []
    if not candidates:
        raise ValueError("Cannot score an empty shortlist.")

    llm = backend or build_llm_backend(cfg)
    has_heatmap = bool(shortlist_result.get("has_heatmap", False))
    duration = float(shortlist_result.get("duration") or 0.0)

    job_dir.mkdir(parents=True, exist_ok=True)
    with stage_timer(video_id, "score", jobs_dir=base_jobs, metadata={"llm_backend": llm.name}):
        base_prompt = _build_scoring_prompt(candidates)
        llm_items: list[LLMClipScore] | None = None
        last_error: Exception | None = None

        for attempt in range(2):
            prompt = base_prompt if attempt == 0 else (
                base_prompt
                + f"\n\nPREVIOUS OUTPUT FAILED JSON VALIDATION ({last_error}). "
                "Respond ONLY with raw valid JSON matching the schema."
            )
            raw_reply = llm.generate(prompt)
            try:
                llm_items = parse_llm_scores(raw_reply)
                break
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = exc

        if llm_items is None:
            raise RuntimeError(f"LLM scoring failed JSON validation after retry: {last_error}")

        scored_clips: list[dict[str, Any]] = []
        for item in llm_items:
            matched = _match_candidate(item, candidates)
            h_val = float(matched.get("heatmap", 0.0)) if has_heatmap else 0.0
            a_val = float(matched.get("audio_norm", 0.0))
            k_val = float(matched.get("completeness", 0.0))
            composite = compute_composite_score(
                heatmap=h_val,
                llm_score_0_10=item.score,
                audio_norm=a_val,
                completeness=k_val,
                has_heatmap=has_heatmap,
                weights=cfg.weights,
            )
            scored_clips.append(
                {
                    "start": round(float(item.start), 3),
                    "end": round(float(item.end), 3),
                    "duration": round(float(item.end) - float(item.start), 3),
                    "score": composite,
                    "llm_score": round(float(item.score), 3),
                    "heatmap": round(h_val, 4),
                    "audio_norm": round(a_val, 4),
                    "completeness": round(k_val, 4),
                    "reason": item.reason.strip(),
                }
            )

        scored_clips.sort(key=lambda c: c["score"], reverse=True)
        payload = {
            "video_id": video_id,
            "duration": duration,
            "has_heatmap": has_heatmap,
            "llm_backend": llm.name,
            "clips": scored_clips,
        }
        _write_json(scores_path, payload)

    return payload

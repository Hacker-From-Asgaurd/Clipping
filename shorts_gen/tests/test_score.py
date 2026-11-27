"""Unit tests for Stage 4 LLM scoring and retry logic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from shorts_gen.app.config import ScoringWeights, load_settings
from shorts_gen.app.score import (
    GeminiBackend,
    OllamaBackend,
    compute_composite_score,
    score_candidates,
)


def _mock_shortlist(has_heatmap: bool = True) -> dict[str, Any]:
    return {
        "video_id": "vid_score",
        "duration": 120.0,
        "has_heatmap": has_heatmap,
        "candidates": [
            {
                "start": 10.0,
                "end": 35.0,
                "text": "Setup and funny punchline!",
                "heatmap": 0.90 if has_heatmap else 0.0,
                "audio_norm": 0.80,
                "completeness": 1.0,
            },
            {
                "start": 60.0,
                "end": 85.0,
                "text": "Quieter explanation segment.",
                "heatmap": 0.20 if has_heatmap else 0.0,
                "audio_norm": 0.30,
                "completeness": 0.5,
            },
        ],
    }


def test_score_candidates_retries_once_on_bad_json_and_computes_s(tmp_path: Path) -> None:
    class FlakyMockBackend:
        name = "mock"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            if self.calls == 1:
                return "Here is my thoughts: {not valid json"
            return json.dumps(
                {
                    "clips": [
                        {"start": 60.0, "end": 85.0, "score": 4.0, "reason": "Slow setup"},
                        {"start": 10.0, "end": 35.0, "score": 9.0, "reason": "Strong comedy punchline"},
                    ]
                }
            )

    backend = FlakyMockBackend()
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    result = score_candidates(_mock_shortlist(has_heatmap=True), settings=cfg, backend=backend, jobs_dir=tmp_path)

    assert backend.calls == 2
    assert len(result["clips"]) == 2
    top = result["clips"][0]
    assert top["start"] == 10.0
    assert top["llm_score"] == 9.0
    # 0.3*0.9 + 0.4*0.9 + 0.15*0.8 + 0.15*1.0 = 0.27 + 0.36 + 0.12 + 0.15 = 0.90
    assert top["score"] == pytest.approx(0.90, abs=1e-4)

    # Cached re-run does not call backend again.
    cached = score_candidates(_mock_shortlist(has_heatmap=True), settings=cfg, backend=backend, jobs_dir=tmp_path)
    assert backend.calls == 2
    assert cached == result


def test_score_candidates_fails_after_second_bad_json(tmp_path: Path) -> None:
    class AlwaysBrokenBackend:
        name = "broken"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            return "not json at all"

    backend = AlwaysBrokenBackend()
    cfg = load_settings(profile_override="cpu_fast", cuda_checker=lambda: False)
    with pytest.raises(RuntimeError, match="failed JSON validation after retry"):
        score_candidates(_mock_shortlist(), settings=cfg, backend=backend, jobs_dir=tmp_path)
    assert backend.calls == 2


def test_composite_score_renormalizes_without_heatmap() -> None:
    weights = ScoringWeights()
    score = compute_composite_score(
        heatmap=0.0,
        llm_score_0_10=10.0,
        audio_norm=1.0,
        completeness=1.0,
        has_heatmap=False,
        weights=weights,
    )
    assert score == pytest.approx(1.0, abs=1e-4)


def test_ollama_and_gemini_backends_parse_responses() -> None:
    payload = json.dumps({"clips": [{"start": 10.0, "end": 35.0, "score": 8.5, "reason": "Hook"}]})

    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"message": {"content": payload}})
    )
    with httpx.Client(transport=transport) as client:
        ollama = OllamaBackend(model="qwen2.5:3b", http_client=client)
        assert ollama.generate("test prompt") == payload

    class FakeModels:
        def generate_content(self, **kwargs: Any):
            assert kwargs["model"] == "gemini-2.5-flash"
            return type("Resp", (), {"text": payload})()

    class FakeGenAIClient:
        models = FakeModels()

    gemini = GeminiBackend(model="gemini-2.5-flash", client=FakeGenAIClient())
    assert gemini.generate("test prompt") == payload

"""Unit tests for src/inference/gemini_explainer.py — no real API calls."""

from __future__ import annotations

from types import SimpleNamespace

import google.genai
import pytest

import src.inference.gemini_explainer as explainer
from src.settings import settings


@pytest.fixture(autouse=True)
def clear_cache() -> None:
    """Each test starts with an empty explanation cache."""
    explainer._cached_explain.cache_clear()


class FakeGemini:
    """Stands in for ``google.genai.Client``; counts calls, can fail on cue."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.failures: list[Exception] = []  # raised by the next calls, in order
        self.text = "Gloves protect your hands from sparks and burns."

    def client(self, api_key: str) -> SimpleNamespace:
        return SimpleNamespace(models=SimpleNamespace(generate_content=self._generate))

    def _generate(self, model: str, contents: str) -> SimpleNamespace:
        self.prompts.append(contents)
        if self.failures:
            raise self.failures.pop(0)
        return SimpleNamespace(text=self.text)


@pytest.fixture
def gemini(monkeypatch: pytest.MonkeyPatch) -> FakeGemini:
    fake = FakeGemini()
    monkeypatch.setattr(settings, "google_api_key", "not-a-real-key")
    monkeypatch.setattr(google.genai, "Client", fake.client)
    return fake


class TestGeminiText:
    def test_gemini_writes_the_explanation(self, gemini: FakeGemini) -> None:
        explained = explainer.explain_failure("welder", ["gloves"], ["no_hardhat"])
        assert explained == (gemini.text, True)
        assert "Missing equipment: gloves" in gemini.prompts[0]
        assert "Violations detected: no_hardhat" in gemini.prompts[0]

    def test_empty_text_falls_back(self, gemini: FakeGemini) -> None:
        gemini.text = "   "
        explained = explainer.explain_failure("welder", ["gloves"], [])
        assert explained.by_gemini is False
        assert "gloves" in explained.text


class TestFallback:
    def test_no_api_key_uses_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "google_api_key", "")
        text, by_gemini = explainer.explain_failure("welder", ["gloves"], ["no_hardhat"])
        assert by_gemini is False
        assert "gloves" in text
        assert "not wearing hardhat" in text
        assert "welder" in text

    def test_gemini_error_degrades_to_fallback(self, gemini: FakeGemini) -> None:
        gemini.failures = [ConnectionError("network down")]
        text, by_gemini = explainer.explain_failure("painter", ["mask"], [])
        assert by_gemini is False
        assert "mask" in text  # fallback produced, no exception escaped

    def test_client_that_cannot_start_degrades_to_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "google_api_key", "not-a-real-key")

        class _BoomClient:
            def __init__(self, api_key: str) -> None:
                raise ConnectionError("network down")

        monkeypatch.setattr(google.genai, "Client", _BoomClient)
        assert explainer.explain_failure("painter", ["mask"], []).by_gemini is False

    def test_a_failed_call_is_not_cached(self, gemini: FakeGemini) -> None:
        """One outage must not pin the fallback on this failure until a restart."""
        gemini.failures = [ConnectionError("network down")]
        assert explainer.explain_failure("welder", ["gloves"], []).by_gemini is False
        assert explainer.explain_failure("welder", ["gloves"], []) == (gemini.text, True)
        assert len(gemini.prompts) == 2


class TestCaching:
    def test_identical_failures_hit_cache(self, gemini: FakeGemini) -> None:
        first = explainer.explain_failure("welder", ["gloves"], [])
        second = explainer.explain_failure("welder", ["gloves"], [])
        assert first == second == (gemini.text, True)  # cached text is still Gemini's
        assert len(gemini.prompts) == 1

    def test_missing_order_does_not_break_cache(self, gemini: FakeGemini) -> None:
        """['a','b'] and ['b','a'] must map to the same cache entry."""
        explainer.explain_failure("welder", ["gloves", "goggles"], [])
        explainer.explain_failure("welder", ["goggles", "gloves"], [])
        assert len(gemini.prompts) == 1
        assert "Missing equipment: gloves, goggles" in gemini.prompts[0]

    def test_different_jobs_are_separate_entries(self, gemini: FakeGemini) -> None:
        explainer.explain_failure("welder", ["gloves"], [])
        explainer.explain_failure("painter", ["gloves"], [])
        assert len(gemini.prompts) == 2

    def test_no_key_never_reaches_the_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "google_api_key", "")
        explainer.explain_failure("welder", ["gloves"], [])
        assert explainer._cached_explain.cache_info().currsize == 0

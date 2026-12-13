"""Which other websites may call the API (PPB_CORS_ORIGINS)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.middleware import add_middleware
from src.settings import Settings, settings


def _allowed_origin(
    monkeypatch: pytest.MonkeyPatch, origins: str, asking: str
) -> str | None:
    """What the server answers a page at ``asking``, or ``None`` for no permission."""
    monkeypatch.setattr(settings, "ppb_cors_origins", origins)
    app = FastAPI()
    add_middleware(app)
    app.get("/ping")(lambda: "pong")
    response = TestClient(app).get("/ping", headers={"Origin": asking})
    assert response.status_code == 200
    return response.headers.get("access-control-allow-origin")


def test_any_website_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    default = Settings.model_fields["ppb_cors_origins"].default
    assert _allowed_origin(monkeypatch, default, "https://other.example") == "*"


def test_empty_allows_no_other_website(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _allowed_origin(monkeypatch, "", "https://other.example") is None


def test_only_the_listed_websites(monkeypatch: pytest.MonkeyPatch) -> None:
    listed = "https://one.example, https://two.example"
    assert _allowed_origin(monkeypatch, listed, "https://two.example") == "https://two.example"
    assert _allowed_origin(monkeypatch, listed, "https://other.example") is None


def test_the_api_keys_are_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deployed server has no Roboflow key, and may have no Google key."""
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    loaded = Settings(_env_file=None)
    assert (loaded.roboflow_api_key, loaded.google_api_key) == ("", "")

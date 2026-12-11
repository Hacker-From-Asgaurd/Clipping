"""Unit and FastAPI integration tests for email & Google OAuth authentication."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient

from shorts_gen.app.api import create_app
from shorts_gen.app.auth import (
    SESSION_COOKIE_NAME,
    AuthUser,
    GoogleOAuthConfig,
    SessionManager,
    UserStore,
    hash_password,
    render_login_page,
    verify_password,
)


def test_password_hashing_and_user_store(tmp_path: Path) -> None:
    hashed = hash_password("MySecret99")
    assert hashed.startswith("pbkdf2_sha256$")
    assert verify_password("MySecret99", hashed) is True
    assert verify_password("WrongPass", hashed) is False
    assert verify_password("MySecret99", "invalid-format") is False

    store = UserStore(tmp_path / "users.json")
    with pytest.raises(ValueError, match="valid email"):
        store.register_email_user("not-an-email", "password123")
    with pytest.raises(ValueError, match="at least 6"):
        store.register_email_user("alice@example.com", "12345")

    created = store.register_email_user("Alice@Example.com", "strongpw", name="Alice")
    assert created.email == "alice@example.com"
    assert created.name == "Alice"
    assert created.provider == "email"

    with pytest.raises(ValueError, match="already exists"):
        store.register_email_user("alice@example.com", "otherpw")

    assert store.authenticate_email_user("ALICE@example.com", "strongpw") is not None
    assert store.authenticate_email_user("alice@example.com", "badpw") is None

    # Google upsert on existing email account keeps password auth working.
    g_user = store.upsert_google_user("alice@example.com", name="Alice G", picture="https://img/p.png")
    assert g_user.picture == "https://img/p.png"
    assert store.authenticate_email_user("alice@example.com", "strongpw") is not None


def test_session_manager_signing_expiry_and_oauth_state() -> None:
    mgr = SessionManager("test-secret-key")
    user = AuthUser(email="bob@example.com", name="Bob", provider="email")
    tok = mgr.issue_session_token(user, ttl_seconds=60)
    verified = mgr.verify_session_token(tok)
    assert verified is not None
    assert verified.email == "bob@example.com"

    # Tampered signature must fail.
    payload_part, sig_part = tok.split(".", 1)
    tampered_sig = ("A" if sig_part[0] != "A" else "B") + sig_part[1:]
    assert mgr.verify_session_token(f"{payload_part}.{tampered_sig}") is None

    expired = mgr.issue_session_token(user, ttl_seconds=-10)
    assert mgr.verify_session_token(expired) is None

    nonce, cookie_tok = mgr.issue_oauth_state("http://127.0.0.1:7860/auth/google/callback")
    assert mgr.verify_oauth_state(cookie_tok, nonce) == "http://127.0.0.1:7860/auth/google/callback"
    assert mgr.verify_oauth_state(cookie_tok, "wrong-nonce") is None


def test_render_login_page_escapes_html_and_shows_options() -> None:
    html_doc = render_login_page(
        error='<script>alert("xss")</script>',
        prefill_email='user"onfocus="x',
        google_configured=False,
        callback_url="http://127.0.0.1:7860/auth/google/callback",
    )
    assert "<script>alert" not in html_doc
    assert "&lt;script&gt;alert" in html_doc
    assert "Continue with Google" in html_doc
    assert 'action="/auth/login"' in html_doc
    assert 'action="/auth/register"' in html_doc


def test_email_signup_login_logout_and_gradio_mount_redirect(tmp_path: Path) -> None:
    app = create_app(
        password="adminpw",
        jobs_dir=tmp_path / "jobs",
        mount_ui=True,
        session_secret="unit-test-secret",
    )

    with TestClient(app) as client:
        # Unauthenticated browser root redirects cleanly to custom login page.
        root_resp = client.get("/", follow_redirects=False)
        assert root_resp.status_code == 302
        assert root_resp.headers["location"] == "/login"

        login_resp = client.get("/login")
        assert login_resp.status_code == 200
        assert "Continue with Google" in login_resp.text
        assert "Sign In with Email" in login_resp.text

        # Unconfigured Google OAuth redirects cleanly back with setup instructions.
        g_unconf = client.get("/auth/google", follow_redirects=False)
        assert g_unconf.status_code == 302
        assert "setup=google" in g_unconf.headers["location"]

        # Register a new email user -> sets session cookie -> redirects to studio.
        reg = client.post(
            "/auth/register",
            data={"name": "Creator One", "email": "creator@example.com", "password": "secret99"},
            follow_redirects=False,
        )
        assert reg.status_code == 303
        assert reg.headers["location"] == "/"
        assert SESSION_COOKIE_NAME in client.cookies

        me = client.get("/auth/me")
        assert me.status_code == 200
        assert me.json()["email"] == "creator@example.com"
        assert me.json()["provider"] == "email"

        # Authenticated session can load mounted Gradio UI at "/" and access API.
        studio = client.get("/")
        assert studio.status_code == 200
        assert client.get("/login", follow_redirects=False).status_code == 302

        # Logout clears session cookie.
        out = client.get("/logout", follow_redirects=False)
        assert out.status_code == 303
        assert "/login" in out.headers["location"]
        assert client.get("/auth/me").status_code == 401

        # Wrong password redirects to login error banner.
        bad_login = client.post(
            "/auth/login",
            data={"email": "creator@example.com", "password": "wrong"},
            follow_redirects=False,
        )
        assert bad_login.status_code == 303
        assert "error=" in bad_login.headers["location"]

        # Admin password shortcut works on email/username login form.
        admin_login = client.post(
            "/auth/login",
            data={"email": "admin", "password": "adminpw"},
            follow_redirects=False,
        )
        assert admin_login.status_code == 303
        assert admin_login.headers["location"] == "/"
        assert client.get("/auth/me").json()["provider"] == "admin"


def test_google_oauth_callback_flow_with_mocked_token_exchange(tmp_path: Path) -> None:
    def _mock_transport(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://oauth2.googleapis.com/token"
        return httpx.Response(200, json={"id_token": "fake-google-jwt", "access_token": "ya29.fake"})

    def _fake_verifier(raw_id_token: str, client_id: str) -> dict[str, Any]:
        assert raw_id_token == "fake-google-jwt"
        assert client_id == "client-123.apps.googleusercontent.com"
        return {
            "email": "Creator@Gmail.com",
            "email_verified": True,
            "name": "Google Creator",
            "picture": "https://example.com/avatar.jpg",
        }

    cfg = GoogleOAuthConfig(
        client_id="client-123.apps.googleusercontent.com",
        client_secret="secret-xyz",
    )
    mock_http = httpx.Client(transport=httpx.MockTransport(_mock_transport))
    app = create_app(
        password="adminpw",
        jobs_dir=tmp_path / "jobs",
        mount_ui=False,
        session_secret="unit-test-secret",
        google_oauth=cfg,
        http_client=mock_http,
        id_token_verifier=_fake_verifier,
    )

    with TestClient(app, base_url="https://demo.hf.space") as client:
        start = client.get(
            "/auth/google",
            headers={"x-forwarded-proto": "https", "host": "demo.hf.space"},
            follow_redirects=False,
        )
        assert start.status_code == 302
        location = start.headers["location"]
        assert location.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
        params = parse_qs(urlparse(location).query)
        assert params["redirect_uri"][0] == "https://demo.hf.space/auth/google/callback"
        state = params["state"][0]

        # Mismatched state is rejected cleanly.
        bad_cb = client.get("/auth/google/callback?code=abc&state=tampered", follow_redirects=False)
        assert bad_cb.status_code == 302
        assert "error=" in bad_cb.headers["location"]

        # Valid state exchanges code, verifies ID token, creates session cookie.
        good_cb = client.get(f"/auth/google/callback?code=auth-code-1&state={state}", follow_redirects=False)
        assert good_cb.status_code == 302
        assert good_cb.headers["location"] == "/"

        # Consumed state cookie cannot be replayed.
        replay_cb = client.get(f"/auth/google/callback?code=auth-code-1&state={state}", follow_redirects=False)
        assert replay_cb.status_code == 302
        assert "error=" in replay_cb.headers["location"]

        me = client.get("/auth/me")
        assert me.status_code == 200
        assert me.json() == {
            "email": "creator@gmail.com",
            "name": "Google Creator",
            "provider": "google",
            "picture": "https://example.com/avatar.jpg",
        }

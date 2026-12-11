"""Authentication, session management, email accounts, Google OAuth, and login page."""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode

import httpx
from fastapi import Request
from pydantic import BaseModel

SESSION_COOKIE_NAME = "shorts_session"
OAUTH_STATE_COOKIE_NAME = "shorts_oauth_state"

_EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_PBKDF2_ITERATIONS = 200_000


def normalize_email(email: str) -> str:
    """Normalize an email address for lookup and storage."""
    return (email or "").strip().lower()


def is_valid_email(email: str) -> bool:
    """Return True if string looks like a valid email address."""
    return bool(_EMAIL_RE.match(normalize_email(email)))


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    if not password:
        raise ValueError("Password must not be empty.")
    raw_salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        raw_salt,
        _PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${raw_salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored PBKDF2 hash in constant time."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return secrets.compare_digest(actual, expected)


class AuthUser(BaseModel):
    """Authenticated user identity attached to sessions."""

    email: str
    name: str = ""
    provider: str = "email"
    picture: str = ""

    @property
    def display_label(self) -> str:
        if self.name and self.email and self.name.lower() != self.email.lower():
            return f"{self.name} ({self.email})"
        return self.email or self.name or "authenticated"


class UserStore:
    """Thread-safe JSON-backed user registry for local email and Google accounts."""

    def __init__(self, store_path: Path | str) -> None:
        self._path = Path(store_path)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def _read_unsafe(self) -> dict[str, dict[str, Any]]:
        if not self._path.exists():
            return {}
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        users = payload.get("users")
        return dict(users) if isinstance(users, dict) else {}

    def _write_unsafe(self, users: dict[str, dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"users": users}, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def get_user(self, email: str) -> AuthUser | None:
        key = normalize_email(email)
        if not key:
            return None
        with self._lock:
            rec = self._read_unsafe().get(key)
        if not isinstance(rec, dict):
            return None
        return AuthUser(
            email=rec.get("email", key),
            name=rec.get("name", ""),
            provider=rec.get("provider", "email"),
            picture=rec.get("picture", ""),
        )

    def register_email_user(self, email: str, password: str, name: str = "") -> AuthUser:
        norm = normalize_email(email)
        if not is_valid_email(norm):
            raise ValueError("Please enter a valid email address.")
        if len(password or "") < 6:
            raise ValueError("Password must be at least 6 characters long.")
        clean_name = (name or "").strip() or norm.split("@", 1)[0]

        with self._lock:
            users = self._read_unsafe()
            if norm in users:
                raise ValueError("An account with this email already exists. Please sign in.")
            now = int(time.time())
            users[norm] = {
                "email": norm,
                "name": clean_name,
                "provider": "email",
                "picture": "",
                "password_hash": hash_password(password),
                "created_at": now,
                "updated_at": now,
            }
            self._write_unsafe(users)

        return AuthUser(email=norm, name=clean_name, provider="email")

    def authenticate_email_user(self, email: str, password: str) -> AuthUser | None:
        norm = normalize_email(email)
        if not norm or not password:
            return None
        with self._lock:
            rec = self._read_unsafe().get(norm)
        if not isinstance(rec, dict):
            return None
        pw_hash = str(rec.get("password_hash") or "")
        if not verify_password(password, pw_hash):
            return None
        return AuthUser(
            email=rec.get("email", norm),
            name=rec.get("name", ""),
            provider=rec.get("provider", "email"),
            picture=rec.get("picture", ""),
        )

    def upsert_google_user(self, email: str, name: str = "", picture: str = "") -> AuthUser:
        norm = normalize_email(email)
        if not is_valid_email(norm):
            raise ValueError("Google account did not return a valid email address.")
        clean_name = (name or "").strip() or norm.split("@", 1)[0]
        clean_picture = (picture or "").strip()

        with self._lock:
            users = self._read_unsafe()
            existing = users.get(norm) or {}
            now = int(time.time())
            record = {
                "email": norm,
                "name": clean_name or existing.get("name") or norm.split("@", 1)[0],
                "provider": "google" if not existing.get("password_hash") else existing.get("provider", "email"),
                "picture": clean_picture or existing.get("picture", ""),
                "created_at": existing.get("created_at", now),
                "updated_at": now,
            }
            if existing.get("password_hash"):
                record["password_hash"] = existing["password_hash"]
            users[norm] = record
            self._write_unsafe(users)

        return AuthUser(
            email=record["email"],
            name=record["name"],
            provider=record["provider"],
            picture=record["picture"],
        )


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(token: str) -> bytes:
    pad = "=" * (-len(token) % 4)
    return base64.urlsafe_b64decode(token + pad)


def resolve_session_secret(
    jobs_dir: Path,
    explicit_secret: str | None = None,
) -> str:
    """Resolve HMAC signing secret from explicit value, env, or persisted key file."""
    env_secret = (explicit_secret or os.getenv("AUTH_SECRET") or "").strip()
    if env_secret:
        return env_secret
    key_path = jobs_dir / "_auth_secret.key"
    if key_path.exists():
        stored = key_path.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    jobs_dir.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_urlsafe(32)
    key_path.write_text(generated, encoding="utf-8")
    return generated


class SessionManager:
    """Stateless HMAC-SHA256 signed session and OAuth state token manager."""

    def __init__(self, secret: str, default_ttl_seconds: int = 7 * 86400) -> None:
        if not secret:
            raise ValueError("Session secret must not be empty.")
        self._secret = secret.encode("utf-8")
        self._default_ttl = default_ttl_seconds

    def _sign_payload(self, payload: dict[str, Any], ttl_seconds: int | None = None) -> str:
        now = int(time.time())
        body = {
            **payload,
            "iat": now,
            "exp": now + (ttl_seconds if ttl_seconds is not None else self._default_ttl),
        }
        raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
        b64 = _b64u_encode(raw)
        sig = hmac.new(self._secret, b64.encode("ascii"), hashlib.sha256).digest()
        return f"{b64}.{_b64u_encode(sig)}"

    def _verify_payload(self, token: str) -> dict[str, Any] | None:
        if not token or "." not in token:
            return None
        b64, sig_part = token.split(".", 1)
        expected_sig = hmac.new(self._secret, b64.encode("ascii"), hashlib.sha256).digest()
        try:
            actual_sig = _b64u_decode(sig_part)
        except Exception:
            return None
        if not secrets.compare_digest(actual_sig, expected_sig):
            return None
        try:
            payload = json.loads(_b64u_decode(b64).decode("utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload

    def issue_session_token(self, user: AuthUser, ttl_seconds: int | None = None) -> str:
        return self._sign_payload(
            {
                "kind": "session",
                "email": user.email,
                "name": user.name,
                "provider": user.provider,
                "picture": user.picture,
            },
            ttl_seconds=ttl_seconds,
        )

    def verify_session_token(self, token: str | None) -> AuthUser | None:
        if not token:
            return None
        payload = self._verify_payload(token)
        if not payload or payload.get("kind") != "session":
            return None
        email = str(payload.get("email") or "").strip()
        if not email:
            return None
        return AuthUser(
            email=email,
            name=str(payload.get("name") or ""),
            provider=str(payload.get("provider") or "email"),
            picture=str(payload.get("picture") or ""),
        )

    def issue_oauth_state(self, redirect_uri: str) -> tuple[str, str]:
        nonce = secrets.token_urlsafe(24)
        cookie_token = self._sign_payload(
            {"kind": "oauth_state", "nonce": nonce, "redirect_uri": redirect_uri},
            ttl_seconds=600,
        )
        return nonce, cookie_token

    def verify_oauth_state(self, cookie_token: str | None, returned_state: str | None) -> str | None:
        if not cookie_token or not returned_state:
            return None
        payload = self._verify_payload(cookie_token)
        if not payload or payload.get("kind") != "oauth_state":
            return None
        expected_nonce = str(payload.get("nonce") or "")
        if not expected_nonce or not secrets.compare_digest(expected_nonce, returned_state):
            return None
        redirect_uri = str(payload.get("redirect_uri") or "")
        return redirect_uri or None


def is_https_request(request: Request) -> bool:
    """Return True when the original client request used HTTPS (direct or proxied)."""
    forwarded_proto = request.headers.get("x-forwarded-proto")
    if forwarded_proto:
        return forwarded_proto.split(",")[0].strip().lower() == "https"
    return (request.url.scheme or "").lower() == "https"


@dataclass(frozen=True)
class GoogleOAuthConfig:
    """Configuration for Google OpenID Connect login."""

    client_id: str = ""
    client_secret: str = ""
    redirect_uri: str = ""
    allowed_emails: tuple[str, ...] = ()

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id.strip() and self.client_secret.strip())

    def resolve_redirect_uri(self, request: Request) -> str:
        if self.redirect_uri.strip():
            return self.redirect_uri.strip()
        forwarded_proto = request.headers.get("x-forwarded-proto")
        forwarded_host = request.headers.get("x-forwarded-host")
        if forwarded_host or forwarded_proto:
            scheme = (forwarded_proto or request.url.scheme or "http").split(",")[0].strip()
            host = (forwarded_host or request.headers.get("host") or request.url.netloc).split(",")[0].strip()
            if host:
                return f"{scheme}://{host}/auth/google/callback"
        base = str(request.base_url).rstrip("/")
        return f"{base}/auth/google/callback"


def load_google_oauth_config(
    client_id: str | None = None,
    client_secret: str | None = None,
    redirect_uri: str | None = None,
    allowed_emails: tuple[str, ...] | list[str] | None = None,
) -> GoogleOAuthConfig:
    """Load Google OAuth credentials from overrides or environment."""
    cid = (client_id if client_id is not None else os.getenv("GOOGLE_CLIENT_ID") or "").strip()
    csec = (client_secret if client_secret is not None else os.getenv("GOOGLE_CLIENT_SECRET") or "").strip()
    ruri = (redirect_uri if redirect_uri is not None else os.getenv("GOOGLE_REDIRECT_URI") or "").strip()
    if allowed_emails is not None:
        allow = tuple(normalize_email(e) for e in allowed_emails if normalize_email(e))
    else:
        raw_allow = os.getenv("GOOGLE_ALLOWED_EMAILS") or ""
        allow = tuple(normalize_email(e) for e in raw_allow.split(",") if normalize_email(e))
    return GoogleOAuthConfig(
        client_id=cid,
        client_secret=csec,
        redirect_uri=ruri,
        allowed_emails=allow,
    )


def build_google_auth_url(cfg: GoogleOAuthConfig, redirect_uri: str, state: str) -> str:
    """Build Google OAuth 2.0 consent URL."""
    query = urlencode(
        {
            "client_id": cfg.client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "access_type": "online",
            "prompt": "select_account",
        }
    )
    return f"https://accounts.google.com/o/oauth2/v2/auth?{query}"


IDTokenVerifier = Callable[[str, str], dict[str, Any]]


def _default_id_token_verifier(raw_id_token: str, client_id: str) -> dict[str, Any]:
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token as google_id_token

    return dict(
        google_id_token.verify_oauth2_token(
            raw_id_token,
            google_requests.Request(),
            client_id,
        )
    )


def exchange_google_code(
    code: str,
    cfg: GoogleOAuthConfig,
    redirect_uri: str,
    http_client: httpx.Client | None = None,
    id_token_verifier: IDTokenVerifier | None = None,
) -> dict[str, str]:
    """Exchange OAuth authorization code for verified Google user claims."""
    if not cfg.is_configured:
        raise RuntimeError("Google OAuth is not configured.")

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=20.0)
    try:
        token_resp = client.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": code,
                "client_id": cfg.client_id,
                "client_secret": cfg.client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )
        token_resp.raise_for_status()
        token_data = token_resp.json()
    finally:
        if own_client:
            client.close()

    raw_id_token = str(token_data.get("id_token") or "")
    if not raw_id_token:
        raise RuntimeError("Google token response did not include an id_token.")

    verifier = id_token_verifier or _default_id_token_verifier
    claims = verifier(raw_id_token, cfg.client_id)

    email = normalize_email(str(claims.get("email") or ""))
    if not email or not is_valid_email(email):
        raise RuntimeError("Google account did not return a valid email.")
    if claims.get("email_verified") is False:
        raise RuntimeError("Google email address is not verified.")
    if cfg.allowed_emails and email not in cfg.allowed_emails:
        raise PermissionError("This Google account is not authorized for this workspace.")

    return {
        "email": email,
        "name": str(claims.get("name") or email.split("@", 1)[0]).strip(),
        "picture": str(claims.get("picture") or "").strip(),
    }


def render_login_page(
    *,
    error: str | None = None,
    message: str | None = None,
    active_tab: str = "signin",
    prefill_email: str = "",
    google_configured: bool = False,
    callback_url: str = "http://127.0.0.1:7860/auth/google/callback",
    show_google_setup: bool = False,
) -> str:
    """Render the responsive dark-mode login/signup HTML page."""
    tab = "register" if active_tab == "register" else "signin"
    esc_email = html.escape(prefill_email, quote=True)
    esc_callback = html.escape(callback_url, quote=True)

    alert_html = ""
    if error:
        alert_html = f'<div class="alert alert-error" role="alert">{html.escape(error)}</div>'
    elif message:
        alert_html = f'<div class="alert alert-ok" role="status">{html.escape(message)}</div>'

    google_badge = (
        '<span class="pill pill-ready">Ready</span>'
        if google_configured
        else '<span class="pill pill-setup">Needs keys</span>'
    )

    setup_open_attr = " open" if (show_google_setup and not google_configured) else ""
    setup_drawer = ""
    if not google_configured:
        setup_drawer = f"""
        <details class="oauth-help"{setup_open_attr}>
          <summary>How to enable one-click Google Sign-In</summary>
          <div class="oauth-help-body">
            <p>Add OAuth 2.0 Web Client credentials in Google Cloud Console with Authorized Redirect URI:</p>
            <code>{esc_callback}</code>
            <p style="margin-top:8px;">Then add to <code>.env</code> and restart the server:</p>
            <code>GOOGLE_CLIENT_ID=...<br>GOOGLE_CLIENT_SECRET=...</code>
          </div>
        </details>
        """

    signin_active = "active" if tab == "signin" else ""
    register_active = "active" if tab == "register" else ""
    signin_hidden = "" if tab == "signin" else " hidden"
    register_hidden = "" if tab == "register" else " hidden"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sign in — shorts_gen Studio</title>
  <style>
    :root {{
      --bg: #070b14;
      --bg-card: rgba(15, 23, 42, 0.82);
      --border: rgba(148, 163, 184, 0.16);
      --border-focus: #6366f1;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #6366f1;
      --accent-hover: #4f46e5;
      --accent-2: #a855f7;
      --err-bg: rgba(239, 68, 68, 0.12);
      --err-border: rgba(239, 68, 68, 0.35);
      --err-text: #fca5a5;
      --ok-bg: rgba(16, 185, 129, 0.12);
      --ok-border: rgba(16, 185, 129, 0.35);
      --ok-text: #6ee7b7;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      min-height: 100vh;
      font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      color: var(--text);
      background:
        radial-gradient(900px 500px at 15% 15%, rgba(99, 102, 241, 0.22), transparent 60%),
        radial-gradient(700px 450px at 85% 85%, rgba(168, 85, 247, 0.18), transparent 60%),
        var(--bg);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px 16px;
    }}
    .shell {{
      width: 100%;
      max-width: 960px;
      display: grid;
      grid-template-columns: 1.05fr 1fr;
      gap: 28px;
      align-items: center;
    }}
    .hero {{
      padding: 20px 12px;
    }}
    .brand {{
      display: inline-flex;
      align-items: center;
      gap: 12px;
      margin-bottom: 24px;
    }}
    .brand-icon {{
      width: 44px;
      height: 44px;
      border-radius: 12px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      display: grid;
      place-items: center;
      box-shadow: 0 10px 30px rgba(99, 102, 241, 0.35);
    }}
    .brand-name {{
      font-size: 1.25rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    .hero h1 {{
      font-size: clamp(1.9rem, 3vw, 2.55rem);
      line-height: 1.15;
      font-weight: 750;
      letter-spacing: -0.03em;
      margin-bottom: 16px;
    }}
    .hero h1 span {{
      background: linear-gradient(120deg, #818cf8, #c084fc, #38bdf8);
      -webkit-background-clip: text;
      background-clip: text;
      color: transparent;
    }}
    .hero p {{
      color: var(--muted);
      font-size: 1rem;
      line-height: 1.6;
      margin-bottom: 26px;
      max-width: 42ch;
    }}
    .feature-list {{
      list-style: none;
      display: grid;
      gap: 12px;
    }}
    .feature-list li {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 0.92rem;
      color: #cbd5e1;
    }}
    .feature-dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: linear-gradient(135deg, #818cf8, #38bdf8);
      flex-shrink: 0;
    }}
    .card {{
      background: var(--bg-card);
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 30px 28px;
      box-shadow: 0 24px 64px rgba(0, 0, 0, 0.5);
    }}
    .card-title {{
      font-size: 1.35rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      margin-bottom: 6px;
    }}
    .card-sub {{
      font-size: 0.9rem;
      color: var(--muted);
      margin-bottom: 20px;
    }}
    .alert {{
      padding: 11px 14px;
      border-radius: 10px;
      font-size: 0.86rem;
      line-height: 1.45;
      margin-bottom: 16px;
    }}
    .alert-error {{
      background: var(--err-bg);
      border: 1px solid var(--err-border);
      color: var(--err-text);
    }}
    .alert-ok {{
      background: var(--ok-bg);
      border: 1px solid var(--ok-border);
      color: var(--ok-text);
    }}
    .google-btn {{
      width: 100%;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      padding: 12px 16px;
      border-radius: 12px;
      border: 1px solid rgba(255, 255, 255, 0.16);
      background: #ffffff;
      color: #0f172a;
      font-size: 0.95rem;
      font-weight: 600;
      text-decoration: none;
      cursor: pointer;
      transition: transform 0.12s ease, box-shadow 0.15s ease, background 0.15s ease;
    }}
    .google-btn:hover {{
      background: #f1f5f9;
      transform: translateY(-1px);
      box-shadow: 0 10px 24px rgba(255, 255, 255, 0.12);
    }}
    .pill {{
      font-size: 0.72rem;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 999px;
      margin-left: auto;
    }}
    .pill-ready {{
      background: rgba(16, 185, 129, 0.15);
      color: #047857;
    }}
    .pill-setup {{
      background: rgba(245, 158, 11, 0.16);
      color: #b45309;
    }}
    .oauth-help {{
      margin-top: 10px;
      font-size: 0.8rem;
      color: var(--muted);
      background: rgba(15, 23, 42, 0.65);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 12px;
    }}
    .oauth-help summary {{
      cursor: pointer;
      color: #cbd5e1;
      font-weight: 500;
    }}
    .oauth-help-body {{
      margin-top: 8px;
      line-height: 1.5;
    }}
    .oauth-help code {{
      display: block;
      margin-top: 4px;
      padding: 6px 8px;
      border-radius: 6px;
      background: rgba(2, 6, 23, 0.8);
      color: #93c5fd;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.76rem;
      word-break: break-all;
    }}
    .divider {{
      display: flex;
      align-items: center;
      gap: 12px;
      color: var(--muted);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin: 20px 0 16px;
    }}
    .divider::before, .divider::after {{
      content: "";
      flex: 1;
      height: 1px;
      background: var(--border);
    }}
    .tabs {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      background: rgba(2, 6, 23, 0.6);
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 4px;
      margin-bottom: 18px;
    }}
    .tab-btn {{
      border: none;
      background: transparent;
      color: var(--muted);
      font-size: 0.88rem;
      font-weight: 600;
      padding: 9px 12px;
      border-radius: 8px;
      cursor: pointer;
      transition: background 0.15s ease, color 0.15s ease;
    }}
    .tab-btn.active {{
      background: rgba(99, 102, 241, 0.22);
      color: #ffffff;
    }}
    .field {{
      margin-bottom: 14px;
    }}
    label {{
      display: block;
      font-size: 0.82rem;
      font-weight: 500;
      color: #cbd5e1;
      margin-bottom: 6px;
    }}
    .input-wrap {{
      position: relative;
      display: flex;
      align-items: center;
    }}
    input[type="text"],
    input[type="email"],
    input[type="password"] {{
      width: 100%;
      padding: 11px 13px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: rgba(2, 6, 23, 0.65);
      color: var(--text);
      font-size: 0.93rem;
      outline: none;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }}
    input.has-eye {{
      padding-right: 44px;
    }}
    input:focus {{
      border-color: var(--border-focus);
      box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.22);
    }}
    .eye-btn {{
      position: absolute;
      right: 10px;
      background: transparent;
      border: none;
      color: var(--muted);
      cursor: pointer;
      padding: 4px 6px;
      font-size: 0.78rem;
      font-weight: 600;
    }}
    .eye-btn:hover {{ color: var(--text); }}
    .submit-btn {{
      width: 100%;
      margin-top: 6px;
      padding: 12px 16px;
      border: none;
      border-radius: 11px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #ffffff;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      box-shadow: 0 10px 26px rgba(99, 102, 241, 0.3);
      transition: transform 0.12s ease, opacity 0.15s ease;
    }}
    .submit-btn:hover {{
      opacity: 0.95;
      transform: translateY(-1px);
    }}
    .footnote {{
      margin-top: 14px;
      font-size: 0.78rem;
      color: var(--muted);
      text-align: center;
      line-height: 1.45;
    }}
    .hidden {{ display: none; }}
    @media (max-width: 820px) {{
      .shell {{ grid-template-columns: 1fr; max-width: 440px; }}
      .hero {{ text-align: center; padding: 6px 0; }}
      .hero p {{ margin-left: auto; margin-right: auto; }}
      .feature-list {{ display: none; }}
    }}
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <div class="brand">
        <div class="brand-icon" aria-hidden="true">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="6 3 20 12 6 21 6 3"></polygon>
          </svg>
        </div>
        <span class="brand-name">shorts_gen</span>
      </div>
      <h1>Turn long videos into <span>viral Shorts</span> in minutes.</h1>
      <p>GPU-accelerated speech transcription, AI highlight scoring, face-centered vertical reframing, and word-highlighted captions.</p>
      <ul class="feature-list">
        <li><span class="feature-dot"></span>YouTube URL or local MP4 upload</li>
        <li><span class="feature-dot"></span>Auto or custom clip counts with 9:16 reframing</li>
        <li><span class="feature-dot"></span>NVENC GPU rendering &amp; instant ZIP export</li>
      </ul>
    </section>

    <section class="card" aria-label="Authentication">
      <h2 class="card-title">Welcome back</h2>
      <p class="card-sub">Sign in with Google or your email account to open the studio.</p>

      {alert_html}

      <a class="google-btn" href="/auth/google">
        <svg width="19" height="19" viewBox="0 0 48 48" aria-hidden="true">
          <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>
          <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>
          <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>
          <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/>
        </svg>
        <span>Continue with Google</span>
        {google_badge}
      </a>
      {setup_drawer}

      <div class="divider">or continue with email</div>

      <div class="tabs" role="tablist">
        <button type="button" class="tab-btn {signin_active}" data-tab="signin" role="tab">Sign In</button>
        <button type="button" class="tab-btn {register_active}" data-tab="register" role="tab">Create Account</button>
      </div>

      <form id="form-signin" class="{signin_hidden}" method="post" action="/auth/login">
        <div class="field">
          <label for="signin-email">Email or admin username</label>
          <input id="signin-email" name="email" type="text" autocomplete="username" placeholder="you@example.com or admin" value="{esc_email}" required />
        </div>
        <div class="field">
          <label for="signin-password">Password</label>
          <div class="input-wrap">
            <input id="signin-password" class="has-eye" name="password" type="password" autocomplete="current-password" placeholder="Enter your password" required />
            <button type="button" class="eye-btn" data-toggle="signin-password" aria-label="Toggle password visibility">Show</button>
          </div>
        </div>
        <button class="submit-btn" type="submit">Sign In with Email</button>
        <p class="footnote">Local admin shortcut: username <code>admin</code> with your configured <code>APP_PASSWORD</code>.</p>
      </form>

      <form id="form-register" class="{register_hidden}" method="post" action="/auth/register">
        <div class="field">
          <label for="reg-name">Full name</label>
          <input id="reg-name" name="name" type="text" autocomplete="name" placeholder="Your name" />
        </div>
        <div class="field">
          <label for="reg-email">Email address</label>
          <input id="reg-email" name="email" type="email" autocomplete="email" placeholder="you@example.com" value="{esc_email}" required />
        </div>
        <div class="field">
          <label for="reg-password">Password (min 6 characters)</label>
          <div class="input-wrap">
            <input id="reg-password" class="has-eye" name="password" type="password" autocomplete="new-password" minlength="6" placeholder="Create a password" required />
            <button type="button" class="eye-btn" data-toggle="reg-password" aria-label="Toggle password visibility">Show</button>
          </div>
        </div>
        <button class="submit-btn" type="submit">Create Email Account</button>
        <p class="footnote">Accounts are stored securely with salted PBKDF2-SHA256 hashes in your local workspace.</p>
      </form>
    </section>
  </main>

  <script>
    (function() {{
      const tabs = document.querySelectorAll(".tab-btn");
      const signinForm = document.getElementById("form-signin");
      const registerForm = document.getElementById("form-register");

      tabs.forEach((btn) => {{
        btn.addEventListener("click", () => {{
          tabs.forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          const target = btn.getAttribute("data-tab");
          signinForm.classList.toggle("hidden", target !== "signin");
          registerForm.classList.toggle("hidden", target !== "register");
        }});
      }});

      document.querySelectorAll(".eye-btn").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          const input = document.getElementById(btn.getAttribute("data-toggle"));
          if (!input) return;
          const isPw = input.type === "password";
          input.type = isPw ? "text" : "password";
          btn.textContent = isPw ? "Hide" : "Show";
        }});
      }});
    }})();
  </script>
</body>
</html>
"""

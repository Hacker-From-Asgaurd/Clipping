"""Stage 9: FastAPI service with single-worker job queue, password auth, and cleanup."""

from __future__ import annotations

import os
import queue
import secrets
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials, HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from shorts_gen.app.auth import (
    OAUTH_STATE_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    AuthUser,
    GoogleOAuthConfig,
    IDTokenVerifier,
    SessionManager,
    UserStore,
    build_google_auth_url,
    exchange_google_code,
    is_https_request,
    load_google_oauth_config,
    normalize_email,
    render_login_page,
    resolve_session_secret,
)
from shorts_gen.app.config import ASPECT_RATIO_FACTORS, Settings, load_settings
from shorts_gen.app.pipeline import cleanup_old_jobs, run_pipeline, run_split_pipeline

_bearer_scheme = HTTPBearer(auto_error=False)
_basic_scheme = HTTPBasic(auto_error=False)


def resolve_app_password(explicit_password: str | None = None) -> str:
    """Resolve the API/UI password from explicit override or environment."""
    return (
        explicit_password
        or os.getenv("APP_PASSWORD")
        or os.getenv("SHORTS_PASSWORD")
        or "shortsgen"
    )


class JobRequest(BaseModel):
    """JSON body for URL-based job submission."""

    url: str
    mode: str = "highlights"
    count: int | str = "auto"
    ratio: str = "9:16"
    profile: str | None = None
    highlight: bool = True
    fallback: str = "blur_letterbox"
    segment_seconds: float = 30.0
    include_remainder: bool = True
    subtitles: bool = False


@dataclass
class JobRecord:
    """In-memory status record for a queued/completed pipeline job."""

    job_id: str
    status: str = "queued"
    params: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    temp_upload_path: Path | None = None


class SingleWorkerJobQueue:
    """Thread-safe single-worker FIFO queue preventing concurrent GPU/CPU OOM."""

    def __init__(
        self,
        runner_fn: Callable[..., dict[str, Any]] = run_pipeline,
        split_runner_fn: Callable[..., dict[str, Any]] = run_split_pipeline,
        jobs_dir: Path | str = "jobs",
        max_age_hours: float = 24.0,
        keep_latest: int = 10,
    ) -> None:
        self._runner_fn = runner_fn
        self._split_runner_fn = split_runner_fn
        self._jobs_dir = Path(jobs_dir)
        self._max_age_hours = max_age_hours
        self._keep_latest = keep_latest
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()
        self._records: dict[str, JobRecord] = {}
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._loop, daemon=True, name="shorts-gen-worker")
        self._worker.start()

    def stop(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            self._queue.put(None)
            self._worker.join(timeout=5.0)

    def submit(self, params: dict[str, Any], temp_upload_path: Path | None = None) -> JobRecord:
        self.start()
        job_id = uuid.uuid4().hex[:12]
        record = JobRecord(job_id=job_id, status="queued", params=params, temp_upload_path=temp_upload_path)
        with self._lock:
            self._records[job_id] = record
        self._queue.put(job_id)
        return record

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._records.get(job_id)

    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                self._queue.task_done()
                break
            with self._lock:
                record = self._records[job_id]
                record.status = "running"

            try:
                profile = record.params.get("profile")
                cfg = load_settings(profile_override=profile)
                if record.params.get("mode") == "split":
                    result = self._split_runner_fn(
                        url=record.params.get("url"),
                        file_path=record.params.get("file_path"),
                        segment_seconds=float(record.params.get("segment_seconds", 30.0)),
                        ratio=record.params.get("ratio", "original"),
                        include_remainder=bool(record.params.get("include_remainder", True)),
                        subtitles=bool(record.params.get("subtitles", False)),
                        highlight=record.params.get("highlight", True),
                        fallback=record.params.get("fallback", "blur_letterbox"),
                        settings=cfg,
                        jobs_dir=self._jobs_dir,
                    )
                else:
                    result = self._runner_fn(
                        url=record.params.get("url"),
                        file_path=record.params.get("file_path"),
                        count=record.params.get("count", "auto"),
                        ratio=record.params.get("ratio", "9:16"),
                        highlight=record.params.get("highlight", True),
                        fallback=record.params.get("fallback", "blur_letterbox"),
                        settings=cfg,
                        jobs_dir=self._jobs_dir,
                    )
                with self._lock:
                    record.result = result
                    record.status = "done"
            except Exception as exc:
                with self._lock:
                    record.error = f"{type(exc).__name__}: {exc}"
                    record.status = "error"
            finally:
                # Always remove temporary uploaded staging file and prune stale jobs.
                if record.temp_upload_path and record.temp_upload_path.exists():
                    record.temp_upload_path.unlink(missing_ok=True)
                cleanup_old_jobs(
                    self._jobs_dir,
                    max_age_hours=self._max_age_hours,
                    keep_latest=self._keep_latest,
                )
                self._queue.task_done()


def create_app(
    password: str | None = None,
    jobs_dir: Path | str | None = None,
    pipeline_runner: Callable[..., dict[str, Any]] = run_pipeline,
    mount_ui: bool = False,
    *,
    split_runner: Callable[..., dict[str, Any]] = run_split_pipeline,
    auth_store_path: Path | str | None = None,
    session_secret: str | None = None,
    google_oauth: GoogleOAuthConfig | None = None,
    http_client: httpx.Client | None = None,
    id_token_verifier: IDTokenVerifier | None = None,
) -> FastAPI:
    """Create the FastAPI application with single-worker queue, auth, and optional Gradio UI."""
    expected_pw = resolve_app_password(password)
    cfg: Settings = load_settings()
    base_jobs = Path(jobs_dir) if jobs_dir is not None else cfg.jobs_dir
    uploads_tmp = base_jobs / "_uploads"
    job_queue = SingleWorkerJobQueue(
        runner_fn=pipeline_runner,
        split_runner_fn=split_runner,
        jobs_dir=base_jobs,
    )
    user_store = UserStore(auth_store_path or (base_jobs / "_users.json"))
    session_mgr = SessionManager(resolve_session_secret(base_jobs, session_secret))
    google_cfg = google_oauth or load_google_oauth_config()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        job_queue.start()
        yield
        job_queue.stop()

    app = FastAPI(title="shorts_gen API", version="0.1.0", lifespan=lifespan)
    app.state.job_queue = job_queue
    app.state.jobs_dir = base_jobs
    app.state.user_store = user_store
    app.state.session_manager = session_mgr

    def _current_session_user(request: Request) -> AuthUser | None:
        return session_mgr.verify_session_token(request.cookies.get(SESSION_COOKIE_NAME))

    def _set_session_cookie(response: RedirectResponse, user: AuthUser, request: Request) -> None:
        token = session_mgr.issue_session_token(user)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            secure=is_https_request(request),
            max_age=7 * 86400,
            path="/",
        )

    def _authenticate_credentials(identifier: str, secret: str) -> AuthUser | None:
        user = user_store.authenticate_email_user(identifier, secret)
        if user is not None:
            return user
        norm_id = normalize_email(identifier)
        admin_email = normalize_email(os.getenv("ADMIN_EMAIL") or "admin@shortsgen.local")
        if norm_id in ("admin", admin_email) and secrets.compare_digest(secret, expected_pw):
            return AuthUser(
                email=norm_id if "@" in norm_id else admin_email,
                name="Admin",
                provider="admin",
            )
        return None

    def verify_auth(
        request: Request,
        bearer: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
        basic: HTTPBasicCredentials | None = Depends(_basic_scheme),
    ) -> str:
        session_user = _current_session_user(request)
        if session_user is not None:
            return session_user.email

        candidate: str | None = None
        if bearer is not None:
            candidate = bearer.credentials
        elif basic is not None:
            if basic.username:
                user = _authenticate_credentials(basic.username, basic.password)
                if user is not None:
                    return user.email
            candidate = basic.password
        elif "x-api-key" in request.headers:
            candidate = request.headers["x-api-key"]

        if not candidate or not secrets.compare_digest(candidate, expected_pw):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing authentication credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return "authenticated"

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "profile": cfg.profile,
            "device": cfg.device,
            "encoder": cfg.encoder,
        }

    def _validate_job_params(
        ratio: str,
        count: int | str,
        mode: str = "highlights",
        segment_seconds: float = 30.0,
    ) -> tuple[str, str, int | str]:
        norm_mode = (mode or "highlights").strip().lower()
        if norm_mode not in ("highlights", "split"):
            raise HTTPException(status_code=422, detail="mode must be 'highlights' or 'split'")

        norm_ratio = "original" if ratio.strip().lower() == "original" else ratio
        allowed_ratios = ("original", *ASPECT_RATIO_FACTORS.keys()) if norm_mode == "split" else tuple(ASPECT_RATIO_FACTORS.keys())
        if norm_ratio not in allowed_ratios:
            raise HTTPException(status_code=422, detail=f"Unsupported ratio '{ratio}'")

        if norm_mode == "split":
            if segment_seconds < 1.0:
                raise HTTPException(status_code=422, detail="segment_seconds must be >= 1.0")
            return norm_mode, norm_ratio, "auto"

        if isinstance(count, str) and count.strip().lower() == "auto":
            return norm_mode, norm_ratio, "auto"
        try:
            n = int(count)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="count must be integer >= 1 or 'auto'") from exc
        if n < 1:
            raise HTTPException(status_code=422, detail="count must be >= 1")
        return norm_mode, norm_ratio, n

    @app.post("/jobs", status_code=status.HTTP_202_ACCEPTED)
    def submit_url_job(
        payload: JobRequest,
        _user: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        norm_mode, norm_ratio, norm_count = _validate_job_params(
            payload.ratio,
            payload.count,
            mode=payload.mode,
            segment_seconds=payload.segment_seconds,
        )
        rec = job_queue.submit(
            {
                "mode": norm_mode,
                "url": payload.url,
                "count": norm_count,
                "ratio": norm_ratio,
                "profile": payload.profile,
                "highlight": payload.highlight,
                "fallback": payload.fallback,
                "segment_seconds": payload.segment_seconds,
                "include_remainder": payload.include_remainder,
                "subtitles": payload.subtitles,
            }
        )
        return {"job_id": rec.job_id, "status": rec.status}

    @app.post("/jobs/upload", status_code=status.HTTP_202_ACCEPTED)
    def submit_upload_job(
        file: UploadFile = File(...),
        mode: str = Form("highlights"),
        count: str = Form("auto"),
        ratio: str = Form("9:16"),
        profile: str | None = Form(None),
        highlight: bool = Form(True),
        fallback: str = Form("blur_letterbox"),
        segment_seconds: float = Form(30.0),
        include_remainder: bool = Form(True),
        subtitles: bool = Form(False),
        _user: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        norm_mode, norm_ratio, norm_count = _validate_job_params(
            ratio,
            count,
            mode=mode,
            segment_seconds=segment_seconds,
        )
        uploads_tmp.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        staged = uploads_tmp / f"upload_{uuid.uuid4().hex[:10]}{suffix}"
        with staged.open("wb") as out:
            shutil.copyfileobj(file.file, out)

        rec = job_queue.submit(
            {
                "mode": norm_mode,
                "file_path": str(staged),
                "count": norm_count,
                "ratio": norm_ratio,
                "profile": profile,
                "highlight": highlight,
                "fallback": fallback,
                "segment_seconds": segment_seconds,
                "include_remainder": include_remainder,
                "subtitles": subtitles,
            },
            temp_upload_path=staged,
        )
        return {"job_id": rec.job_id, "status": rec.status}

    @app.get("/jobs/{job_id}")
    def get_job_status(job_id: str, _user: str = Depends(verify_auth)) -> dict[str, Any]:
        rec = job_queue.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "job_id": rec.job_id,
            "status": rec.status,
            "result": rec.result,
            "error": rec.error,
        }

    @app.get("/jobs/{job_id}/zip")
    def download_job_zip(job_id: str, _user: str = Depends(verify_auth)) -> FileResponse:
        rec = job_queue.get(job_id)
        if rec is None or rec.status != "done" or not rec.result:
            raise HTTPException(status_code=404, detail="Completed job ZIP not found")
        zip_path = Path(rec.result["zip_path"])
        if not zip_path.exists():
            raise HTTPException(status_code=404, detail="ZIP archive missing on disk")
        return FileResponse(path=str(zip_path), filename=zip_path.name, media_type="application/zip")

    @app.get("/jobs/{job_id}/clips/{filename}")
    def download_job_clip(
        job_id: str,
        filename: str,
        _user: str = Depends(verify_auth),
    ) -> FileResponse:
        rec = job_queue.get(job_id)
        if rec is None or rec.status != "done" or not rec.result:
            raise HTTPException(status_code=404, detail="Completed job not found")
        for clip in rec.result.get("clips") or []:
            clip_path = Path(clip["output_path"])
            if clip_path.name == filename and clip_path.exists():
                return FileResponse(path=str(clip_path), filename=clip_path.name, media_type="video/mp4")
        raise HTTPException(status_code=404, detail="Clip file not found")

    @app.get("/login", response_class=HTMLResponse)
    def login_page(
        request: Request,
        error: str | None = None,
        msg: str | None = None,
        tab: str = "signin",
        email: str = "",
        setup: str = "",
    ):
        if _current_session_user(request) is not None:
            return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)
        return HTMLResponse(
            render_login_page(
                error=error,
                message=msg,
                active_tab=tab,
                prefill_email=email,
                google_configured=google_cfg.is_configured,
                callback_url=google_cfg.resolve_redirect_uri(request),
                show_google_setup=(setup == "google"),
            )
        )

    @app.post("/auth/login")
    def auth_email_login(
        request: Request,
        email: str = Form(...),
        password: str = Form(...),
    ) -> RedirectResponse:
        user = _authenticate_credentials(email, password)
        if user is None:
            return RedirectResponse(
                url=f"/login?tab=signin&email={quote_plus(email)}&error={quote_plus('Invalid email/username or password.')}",
                status_code=status.HTTP_303_SEE_OTHER,
            )
        resp = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        _set_session_cookie(resp, user, request)
        return resp

    @app.post("/auth/register")
    def auth_email_register(
        request: Request,
        email: str = Form(...),
        password: str = Form(...),
        name: str = Form(""),
    ) -> RedirectResponse:
        try:
            user = user_store.register_email_user(email=email, password=password, name=name)
        except ValueError as exc:
            return RedirectResponse(
                url=f"/login?tab=register&email={quote_plus(email)}&error={quote_plus(str(exc))}",
                status_code=status.HTTP_303_SEE_OTHER,
            )
        resp = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
        _set_session_cookie(resp, user, request)
        return resp

    @app.get("/auth/google")
    def auth_google_start(request: Request) -> RedirectResponse:
        if not google_cfg.is_configured:
            err = "Google Sign-In is not configured yet. Add GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env or sign in with Email below."
            return RedirectResponse(
                url=f"/login?setup=google&error={quote_plus(err)}",
                status_code=status.HTTP_302_FOUND,
            )
        redirect_uri = google_cfg.resolve_redirect_uri(request)
        state, state_cookie = session_mgr.issue_oauth_state(redirect_uri)
        resp = RedirectResponse(
            url=build_google_auth_url(google_cfg, redirect_uri, state),
            status_code=status.HTTP_302_FOUND,
        )
        resp.set_cookie(
            key=OAUTH_STATE_COOKIE_NAME,
            value=state_cookie,
            httponly=True,
            samesite="lax",
            secure=is_https_request(request),
            max_age=600,
            path="/",
        )
        return resp

    @app.get("/auth/google/callback")
    def auth_google_callback(
        request: Request,
        code: str = "",
        state: str = "",
        error: str = "",
    ) -> RedirectResponse:
        if error:
            return RedirectResponse(
                url=f"/login?error={quote_plus(f'Google sign-in declined: {error}')}",
                status_code=status.HTTP_302_FOUND,
            )
        redirect_uri = session_mgr.verify_oauth_state(
            request.cookies.get(OAUTH_STATE_COOKIE_NAME),
            state,
        )
        if not redirect_uri or not code:
            return RedirectResponse(
                url=f"/login?error={quote_plus('Invalid or expired Google OAuth session. Please try again.')}",
                status_code=status.HTTP_302_FOUND,
            )
        try:
            claims = exchange_google_code(
                code=code,
                cfg=google_cfg,
                redirect_uri=redirect_uri,
                http_client=http_client,
                id_token_verifier=id_token_verifier,
            )
            user = user_store.upsert_google_user(
                email=claims["email"],
                name=claims["name"],
                picture=claims["picture"],
            )
        except Exception as exc:
            resp = RedirectResponse(
                url=f"/login?error={quote_plus(f'Google sign-in failed: {exc}')}",
                status_code=status.HTTP_302_FOUND,
            )
            resp.delete_cookie(OAUTH_STATE_COOKIE_NAME, path="/")
            return resp

        resp = RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)
        resp.delete_cookie(OAUTH_STATE_COOKIE_NAME, path="/")
        _set_session_cookie(resp, user, request)
        return resp

    @app.get("/logout")
    @app.post("/logout")
    def auth_logout() -> RedirectResponse:
        resp = RedirectResponse(
            url=f"/login?msg={quote_plus('Signed out successfully.')}",
            status_code=status.HTTP_303_SEE_OTHER,
        )
        resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
        resp.delete_cookie(OAUTH_STATE_COOKIE_NAME, path="/")
        return resp

    @app.get("/auth/me")
    def auth_me(request: Request) -> dict[str, Any]:
        user = _current_session_user(request)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Not authenticated",
            )
        return user.model_dump()

    if mount_ui:
        import gradio as gr
        from shorts_gen.app.ui import build_gradio_blocks

        def _gradio_auth_dependency(request: Request) -> str | None:
            user = _current_session_user(request)
            return user.display_label if user is not None else None

        @app.middleware("http")
        async def _redirect_unauthenticated_root(request: Request, call_next):
            if (
                request.method == "GET"
                and request.url.path == "/"
                and _current_session_user(request) is None
            ):
                return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
            return await call_next(request)

        blocks = build_gradio_blocks(
            jobs_dir=base_jobs,
            runner_fn=pipeline_runner,
            split_runner_fn=split_runner,
        )
        app = gr.mount_gradio_app(
            app,
            blocks,
            path="/",
            auth_dependency=_gradio_auth_dependency,
        )

    return app


os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")


def __getattr__(name: str) -> Any:
    if name == "app":
        globals()["app"] = create_app(mount_ui=os.getenv("MOUNT_UI", "1") == "1")
        return globals()["app"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

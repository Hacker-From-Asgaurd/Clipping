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

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials, HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from shorts_gen.app.config import ASPECT_RATIO_FACTORS, Settings, load_settings
from shorts_gen.app.pipeline import cleanup_old_jobs, run_pipeline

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
    count: int | str = "auto"
    ratio: str = "9:16"
    profile: str | None = None
    highlight: bool = True
    fallback: str = "blur_letterbox"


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
        jobs_dir: Path | str = "jobs",
        max_age_hours: float = 24.0,
        keep_latest: int = 10,
    ) -> None:
        self._runner_fn = runner_fn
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
) -> FastAPI:
    """Create the FastAPI application with single-worker queue, auth, and optional Gradio UI."""
    expected_pw = resolve_app_password(password)
    cfg: Settings = load_settings()
    base_jobs = Path(jobs_dir) if jobs_dir is not None else cfg.jobs_dir
    uploads_tmp = base_jobs / "_uploads"
    job_queue = SingleWorkerJobQueue(runner_fn=pipeline_runner, jobs_dir=base_jobs)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        job_queue.start()
        yield
        job_queue.stop()

    app = FastAPI(title="shorts_gen API", version="0.1.0", lifespan=lifespan)
    app.state.job_queue = job_queue
    app.state.jobs_dir = base_jobs

    def verify_auth(
        request: Request,
        bearer: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
        basic: HTTPBasicCredentials | None = Depends(_basic_scheme),
    ) -> str:
        candidate: str | None = None
        if bearer is not None:
            candidate = bearer.credentials
        elif basic is not None:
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

    def _validate_ratio_and_count(ratio: str, count: int | str) -> int | str:
        if ratio not in ASPECT_RATIO_FACTORS:
            raise HTTPException(status_code=422, detail=f"Unsupported ratio '{ratio}'")
        if isinstance(count, str) and count.strip().lower() == "auto":
            return "auto"
        try:
            n = int(count)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="count must be integer >= 1 or 'auto'") from exc
        if n < 1:
            raise HTTPException(status_code=422, detail="count must be >= 1")
        return n

    @app.post("/jobs", status_code=status.HTTP_202_ACCEPTED)
    def submit_url_job(
        payload: JobRequest,
        _user: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        norm_count = _validate_ratio_and_count(payload.ratio, payload.count)
        rec = job_queue.submit(
            {
                "url": payload.url,
                "count": norm_count,
                "ratio": payload.ratio,
                "profile": payload.profile,
                "highlight": payload.highlight,
                "fallback": payload.fallback,
            }
        )
        return {"job_id": rec.job_id, "status": rec.status}

    @app.post("/jobs/upload", status_code=status.HTTP_202_ACCEPTED)
    def submit_upload_job(
        file: UploadFile = File(...),
        count: str = Form("auto"),
        ratio: str = Form("9:16"),
        profile: str | None = Form(None),
        highlight: bool = Form(True),
        fallback: str = Form("blur_letterbox"),
        _user: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        norm_count = _validate_ratio_and_count(ratio, count)
        uploads_tmp.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        staged = uploads_tmp / f"upload_{uuid.uuid4().hex[:10]}{suffix}"
        with staged.open("wb") as out:
            shutil.copyfileobj(file.file, out)

        rec = job_queue.submit(
            {
                "file_path": str(staged),
                "count": norm_count,
                "ratio": ratio,
                "profile": profile,
                "highlight": highlight,
                "fallback": fallback,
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

    if mount_ui:
        import gradio as gr
        from shorts_gen.app.ui import build_gradio_blocks

        blocks = build_gradio_blocks(jobs_dir=base_jobs, runner_fn=pipeline_runner)
        app = gr.mount_gradio_app(
            app,
            blocks,
            path="/",
            auth=("admin", expected_pw),
            auth_message="Enter shorts_gen password",
        )

    return app


os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")


def __getattr__(name: str) -> Any:
    if name == "app":
        globals()["app"] = create_app(mount_ui=os.getenv("MOUNT_UI", "1") == "1")
        return globals()["app"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

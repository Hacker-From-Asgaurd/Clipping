"""Cooperative job cancellation token and subprocess lifecycle manager."""

from __future__ import annotations

import subprocess
import threading
import time
from typing import Any


class JobCancelledError(RuntimeError):
    """Raised when an active pipeline job is cancelled by the user."""


class CancelToken:
    """Thread-safe cancellation token that tracks and terminates active subprocesses."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen[str]] = set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise JobCancelledError("Job cancelled by user.")

    def cancel(self) -> None:
        """Signal cancellation and immediately terminate any active child subprocesses."""
        self._event.set()
        with self._lock:
            active = list(self._procs)
        for proc in active:
            self._terminate_proc(proc)

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def run_subprocess(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        """Run a command while listening for cancellation to kill yt-dlp/ffmpeg promptly."""
        self.check()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        with self._lock:
            self._procs.add(proc)

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []

        def _drain(stream: Any, bucket: list[str]) -> None:
            if stream is None:
                return
            try:
                bucket.append(stream.read())
            except Exception:
                pass

        t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
        t_out.start()
        t_err.start()

        try:
            while proc.poll() is None:
                if self._event.is_set():
                    self._terminate_proc(proc)
                    raise JobCancelledError("Job cancelled by user.")
                time.sleep(0.15)

            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            if self._event.is_set():
                raise JobCancelledError("Job cancelled by user.")
            return subprocess.CompletedProcess(
                cmd,
                proc.returncode,
                stdout="".join(stdout_chunks),
                stderr="".join(stderr_chunks),
            )
        finally:
            with self._lock:
                self._procs.discard(proc)


class CancelController:
    """Tracks the single active UI job token so Stop/Cancel resets and starts cleanly."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: CancelToken | None = None

    def begin(self) -> CancelToken:
        with self._lock:
            if self._active is not None:
                self._active.cancel()
            token = CancelToken()
            self._active = token
            return token

    def cancel(self) -> bool:
        with self._lock:
            token = self._active
        if token is None:
            return False
        token.cancel()
        return True

    def finish(self, token: CancelToken) -> None:
        with self._lock:
            if self._active is token:
                self._active = None

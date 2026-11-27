"""Per-stage wall-clock timing logger writing jobs/<video_id>/timings.json."""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_TIMINGS_LOCK = threading.Lock()


def timings_path_for(video_id: str, jobs_dir: Path | str = "jobs") -> Path:
    """Return the path to jobs/<video_id>/timings.json."""
    return Path(jobs_dir) / video_id / "timings.json"


def load_timings(video_id: str, jobs_dir: Path | str = "jobs") -> dict[str, Any]:
    """Load existing timings JSON for a video, or return a fresh skeleton."""
    path = timings_path_for(video_id, jobs_dir)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"video_id": video_id, "stages": {}, "total_seconds": 0.0}


def save_timings(video_id: str, data: dict[str, Any], jobs_dir: Path | str = "jobs") -> Path:
    """Persist timings JSON atomically under jobs/<video_id>/timings.json."""
    path = timings_path_for(video_id, jobs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    stages = data.get("stages", {})
    data["total_seconds"] = round(
        sum(float(entry.get("wall_seconds", 0.0)) for entry in stages.values()), 4
    )
    tmp_path = path.with_name(f"{path.stem}.{threading.get_ident()}.json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        for attempt in range(5):
            try:
                tmp_path.replace(path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


@contextmanager
def stage_timer(
    video_id: str,
    stage: str,
    jobs_dir: Path | str = "jobs",
    metadata: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Measure wall-clock time for a pipeline stage and persist it to timings.json."""
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    record: dict[str, Any] = {
        "started_at": started_at,
        "status": "running",
    }
    if metadata:
        record["metadata"] = dict(metadata)

    status = "ok"
    error_msg: str | None = None
    try:
        yield record
    except BaseException as exc:
        status = "error"
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = round(time.perf_counter() - t0, 4)
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        record["wall_seconds"] = elapsed
        record["status"] = status
        if error_msg is not None:
            record["error"] = error_msg

        with _TIMINGS_LOCK:
            data = load_timings(video_id, jobs_dir)
            data.setdefault("stages", {})[stage] = record
            save_timings(video_id, data, jobs_dir)

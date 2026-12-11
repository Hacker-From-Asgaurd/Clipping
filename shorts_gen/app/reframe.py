"""Stage 6: Aspect-ratio reframing with YuNet face tracking, EMA smoothing, and fallbacks."""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from shorts_gen.app.cancel import CancelToken
from shorts_gen.app.config import ASPECT_RATIO_FACTORS, Settings, load_settings
from shorts_gen.app.timing import stage_timer

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DEFAULT_YUNET_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "face_detection_yunet_2023mar.onnx"
)


class FaceDetector(Protocol):
    """Protocol for frame-level face bounding-box detection."""

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        """Return list of (x, y, w, h, score) in pixel coordinates of frame_bgr."""
        ...


class YuNetFaceDetector:
    """OpenCV FaceDetectorYN wrapper (verified against opencv-python-headless 5.1)."""

    def __init__(self, model_path: Path | str | None = None, score_threshold: float = 0.6) -> None:
        self.model_path = ensure_yunet_model(Path(model_path) if model_path else DEFAULT_YUNET_PATH)
        self.score_threshold = score_threshold
        self._detector: Any | None = None
        self._input_size: tuple[int, int] | None = None

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        h, w = frame_bgr.shape[:2]
        size = (w, h)
        if self._detector is None:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                size,
                self.score_threshold,
                0.3,
                5000,
            )
            self._input_size = size
        elif self._input_size != size:
            self._detector.setInputSize(size)
            self._input_size = size

        _, faces = self._detector.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return []
        results: list[tuple[float, float, float, float, float]] = []
        for row in faces:
            fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            score = float(row[14]) if len(row) > 14 else 1.0
            results.append((fx, fy, fw, fh, score))
        return results


def ensure_yunet_model(model_path: Path = DEFAULT_YUNET_PATH) -> Path:
    """Ensure the lightweight YuNet ONNX face model is present locally."""
    if model_path.exists() and model_path.stat().st_size > 10_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(YUNET_URL, model_path)
    return model_path


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def compute_crop_dimensions(src_w: int, src_h: int, ratio: str) -> tuple[int, int]:
    """Compute largest even (crop_w, crop_h) inside (src_w, src_h) matching ratio."""
    if ratio not in ASPECT_RATIO_FACTORS:
        raise ValueError(f"Unsupported ratio '{ratio}'.")
    rw, rh = ASPECT_RATIO_FACTORS[ratio]
    target_ar = rw / rh
    src_ar = src_w / max(1, src_h)

    if src_ar > target_ar:
        crop_h = src_h
        crop_w = int(round(src_h * target_ar))
    else:
        crop_w = src_w
        crop_h = int(round(src_w / target_ar))

    crop_w = max(2, min(src_w, crop_w - (crop_w % 2)))
    crop_h = max(2, min(src_h, crop_h - (crop_h % 2)))
    return crop_w, crop_h


def ema_smooth_centers(
    samples: list[tuple[float, float, float]],
    alpha: float = 0.25,
    deadzone_norm: float = 0.015,
) -> list[tuple[float, float, float]]:
    """Smooth normalized (t_rel, cx, cy) coordinates with EMA and anti-jitter deadzone."""
    if not samples:
        return []
    smoothed: list[tuple[float, float, float]] = []
    sx = max(0.0, min(1.0, samples[0][1]))
    sy = max(0.0, min(1.0, samples[0][2]))
    smoothed.append((round(samples[0][0], 3), round(sx, 4), round(sy, 4)))

    for t_rel, cx, cy in samples[1:]:
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        cand_x = alpha * cx + (1.0 - alpha) * sx
        cand_y = alpha * cy + (1.0 - alpha) * sy
        if abs(cand_x - sx) >= deadzone_norm:
            sx = cand_x
        if abs(cand_y - sy) >= deadzone_norm:
            sy = cand_y
        smoothed.append((round(t_rel, 3), round(sx, 4), round(sy, 4)))

    return smoothed


def _compress_keyframes(
    keyframes: list[tuple[float, int, int]],
    min_delta_px: int = 4,
) -> list[tuple[float, int, int]]:
    """Collapse consecutive keyframes whose crop origin barely moves to prevent jitter."""
    if not keyframes:
        return []
    compressed = [keyframes[0]]
    for t_rel, x, y in keyframes[1:-1]:
        _, px, py = compressed[-1]
        if abs(x - px) >= min_delta_px or abs(y - py) >= min_delta_px:
            compressed.append((t_rel, x, y))
    if len(keyframes) > 1:
        last = keyframes[-1]
        if abs(last[1] - compressed[-1][1]) >= min_delta_px or abs(last[2] - compressed[-1][2]) >= min_delta_px:
            compressed.append(last)
    return compressed


def build_piecewise_expr(points: list[tuple[float, int]], max_segments: int = 45) -> str:
    """Convert [(t_rel, coord_px), ...] into a compact piecewise-linear ffmpeg expression."""
    if not points:
        return "0"
    if len(points) == 1:
        return str(int(points[0][1]))

    # Downsample uniformly if very long so ffmpeg filter string stays compact.
    if len(points) > max_segments:
        step = (len(points) - 1) / (max_segments - 1)
        sampled = [points[round(i * step)] for i in range(max_segments)]
        points = sampled

    # If all values are identical, emit constant.
    vals = {v for _, v in points}
    if len(vals) == 1:
        return str(int(points[0][1]))

    terms: list[str] = []
    for idx, ((t0, v0), (t1, v1)) in enumerate(zip(points, points[1:])):
        dt = max(0.001, t1 - t0)
        if v0 == v1:
            seg_expr = f"{v0}"
        else:
            seg_expr = f"({v0}+({v1 - v0})*(t-{t0:.3f})/{dt:.3f})"
        # Half-open intervals [t0, t1) ensure exactly one term is active on frame boundaries.
        cond = f"lt(t,{t1:.3f})" if idx == 0 and t0 <= 0.0 else f"gte(t,{t0:.3f})*lt(t,{t1:.3f})"
        terms.append(f"{cond}*{seg_expr}")

    last_t, last_v = points[-1]
    terms.append(f"gte(t,{last_t:.3f})*{last_v}")
    return "+".join(terms)


def _sample_faces_from_video(
    media_path: Path | str,
    start: float,
    end: float,
    detector: FaceDetector,
    sample_fps: float = 2.5,
    analysis_width: int = 320,
    cancel_token: CancelToken | None = None,
) -> tuple[int, int, int, list[tuple[float, float, float]]]:
    """Sample frames at sample_fps on ~320px frames and return raw face centers."""
    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for reframing: {media_path}")

    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if src_w <= 0 or src_h <= 0:
            raise RuntimeError(f"Invalid video dimensions ({src_w}x{src_h}) for {media_path}")

        duration = max(0.1, end - start)
        step = 1.0 / max(1.0, sample_fps)
        timestamps: list[float] = []
        t = 0.0
        while t <= duration + 1e-6:
            timestamps.append(round(t, 3))
            t += step

        scale = min(1.0, analysis_width / max(1, src_w))
        det_w = max(32, int(round(src_w * scale)))
        det_h = max(32, int(round(src_h * scale)))

        raw_centers: list[tuple[float, float, float]] = []
        total_sampled = 0

        for t_rel in timestamps:
            if cancel_token is not None:
                cancel_token.check()
            abs_ms = (start + t_rel) * 1000.0
            cap.set(cv2.CAP_PROP_POS_MSEC, abs_ms)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            total_sampled += 1
            resized = (
                cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
                if (det_w, det_h) != (src_w, src_h)
                else frame
            )
            faces = detector.detect(resized)
            if not faces:
                continue
            # Prefer largest prominent face weighted by score.
            fx, fy, fw, fh, _ = max(faces, key=lambda b: (b[2] * b[3]) * max(0.1, b[4]))
            cx = (fx + fw * 0.5) / det_w
            cy = (fy + fh * 0.5) / det_h
            raw_centers.append((t_rel, cx, cy))

        return src_w, src_h, total_sampled, raw_centers
    finally:
        cap.release()


def plan_reframe(
    media_path: Path | str,
    start: float,
    end: float,
    ratio: str = "9:16",
    video_id: str | None = None,
    clip_index: int = 1,
    settings: Settings | None = None,
    jobs_dir: Path | str | None = None,
    fallback: str = "blur_letterbox",
    sample_fps: float = 2.5,
    detector: FaceDetector | None = None,
    force: bool = False,
    cancel_token: CancelToken | None = None,
    cache_path: Path | str | None = None,
) -> dict[str, Any]:
    """Compute an aspect-ratio reframe plan and ffmpeg filtergraph for one clip."""
    if fallback not in ("blur_letterbox", "center"):
        raise ValueError(f"Unsupported fallback '{fallback}'. Expected 'blur_letterbox' or 'center'.")

    cfg = settings or load_settings()
    base_jobs = Path(jobs_dir) if jobs_dir is not None else cfg.jobs_dir
    is_original = ratio.strip().lower() == "original"
    norm_ratio = "original" if is_original else ratio
    out_w, out_h = (0, 0) if is_original else cfg.target_dimensions(norm_ratio)

    ratio_tag = norm_ratio.replace(":", "x")
    resolved_cache = (
        Path(cache_path)
        if cache_path is not None
        else (base_jobs / video_id / f"reframe_clip{clip_index}_{ratio_tag}.json" if video_id else None)
    )
    if resolved_cache and not force and resolved_cache.exists():
        return json.loads(resolved_cache.read_text(encoding="utf-8"))

    def _compute() -> dict[str, Any]:
        if is_original:
            cap = cv2.VideoCapture(str(media_path))
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open video for dimensions: {media_path}")
            try:
                src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            finally:
                cap.release()
            if src_w <= 0 or src_h <= 0:
                raise RuntimeError(f"Invalid video dimensions ({src_w}x{src_h}) for {media_path}")
            even_w = max(2, src_w - (src_w % 2))
            even_h = max(2, src_h - (src_h % 2))
            needs_even_scale = (even_w, even_h) != (src_w, src_h)
            return {
                "mode": "original",
                "ratio": "original",
                "src_width": src_w,
                "src_height": src_h,
                "out_width": even_w,
                "out_height": even_h,
                "crop_w": src_w,
                "crop_h": src_h,
                "faces_detected": 0,
                "frames_sampled": 0,
                "face_coverage": 0.0,
                "filter_type": "vf" if needs_even_scale else "none",
                "vf": f"scale={even_w}:{even_h},setsar=1" if needs_even_scale else None,
                "filter_complex": None,
                "keyframes": [],
            }

        face_det = detector or YuNetFaceDetector()
        src_w, src_h, total_sampled, raw_centers = _sample_faces_from_video(
            media_path=media_path,
            start=start,
            end=end,
            detector=face_det,
            sample_fps=sample_fps,
            cancel_token=cancel_token,
        )
        crop_w, crop_h = compute_crop_dimensions(src_w, src_h, norm_ratio)
        src_ar = src_w / max(1, src_h)
        rw, rh = ASPECT_RATIO_FACTORS[norm_ratio]
        target_ar = rw / rh

        # If source already matches target aspect ratio, direct scale is sufficient.
        if abs(src_ar - target_ar) < 0.03:
            vf = f"scale={out_w}:{out_h}:flags=lanczos,setsar=1"
            return {
                "mode": "passthrough",
                "ratio": ratio,
                "src_width": src_w,
                "src_height": src_h,
                "out_width": out_w,
                "out_height": out_h,
                "crop_w": src_w,
                "crop_h": src_h,
                "faces_detected": len(raw_centers),
                "frames_sampled": total_sampled,
                "face_coverage": round(len(raw_centers) / max(1, total_sampled), 3),
                "filter_type": "vf",
                "vf": vf,
                "filter_complex": None,
                "keyframes": [],
            }

        coverage = len(raw_centers) / max(1, total_sampled)
        if raw_centers and coverage >= 0.1:
            smoothed = ema_smooth_centers(raw_centers, alpha=0.25, deadzone_norm=0.015)
            max_x = max(0, src_w - crop_w)
            max_y = max(0, src_h - crop_h)
            px_frames = [
                (
                    t_rel,
                    int(round(max(0.0, min(float(max_x), cx * src_w - crop_w / 2.0)))),
                    int(round(max(0.0, min(float(max_y), cy * src_h - crop_h / 2.0)))),
                )
                for t_rel, cx, cy in smoothed
            ]
            # Anchor start at t=0.0 so ffmpeg crop expression is well-defined from frame 0.
            if px_frames[0][0] > 0.0:
                px_frames.insert(0, (0.0, px_frames[0][1], px_frames[0][2]))
            keyframes = _compress_keyframes(px_frames, min_delta_px=4)
            x_expr = build_piecewise_expr([(t, x) for t, x, _ in keyframes])
            y_expr = build_piecewise_expr([(t, y) for t, _, y in keyframes])
            vf = f"crop=w={crop_w}:h={crop_h}:x='{x_expr}':y='{y_expr}',scale={out_w}:{out_h}:flags=lanczos,setsar=1"
            return {
                "mode": "face",
                "ratio": ratio,
                "src_width": src_w,
                "src_height": src_h,
                "out_width": out_w,
                "out_height": out_h,
                "crop_w": crop_w,
                "crop_h": crop_h,
                "faces_detected": len(raw_centers),
                "frames_sampled": total_sampled,
                "face_coverage": round(coverage, 3),
                "filter_type": "vf",
                "vf": vf,
                "filter_complex": None,
                "keyframes": [{"t": t, "x": x, "y": y} for t, x, y in keyframes],
            }

        # Fallback when no face is reliably detected.
        if fallback == "center":
            cx = max(0, (src_w - crop_w) // 2)
            cy = max(0, (src_h - crop_h) // 2)
            vf = f"crop=w={crop_w}:h={crop_h}:x={cx}:y={cy},scale={out_w}:{out_h}:flags=lanczos,setsar=1"
            return {
                "mode": "center",
                "ratio": ratio,
                "src_width": src_w,
                "src_height": src_h,
                "out_width": out_w,
                "out_height": out_h,
                "crop_w": crop_w,
                "crop_h": crop_h,
                "faces_detected": 0,
                "frames_sampled": total_sampled,
                "face_coverage": 0.0,
                "filter_type": "vf",
                "vf": vf,
                "filter_complex": None,
                "keyframes": [{"t": 0.0, "x": cx, "y": cy}],
            }

        # Default fallback: blurred-background letterbox (zero content cropped).
        filter_complex = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur=20:5,setsar=1[bgblur];"
            f"[fg]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,setsar=1[fgfit];"
            f"[bgblur][fgfit]overlay=(W-w)/2:(H-h)/2[reframed]"
        )
        return {
            "mode": "blur_letterbox",
            "ratio": ratio,
            "src_width": src_w,
            "src_height": src_h,
            "out_width": out_w,
            "out_height": out_h,
            "crop_w": src_w,
            "crop_h": src_h,
            "faces_detected": 0,
            "frames_sampled": total_sampled,
            "face_coverage": 0.0,
            "filter_type": "filter_complex",
            "vf": None,
            "filter_complex": filter_complex,
            "keyframes": [],
        }

    if video_id:
        with stage_timer(
            video_id,
            f"reframe_clip{clip_index}",
            jobs_dir=base_jobs,
            metadata={"ratio": norm_ratio},
        ):
            plan = _compute()
            if resolved_cache:
                _write_json(resolved_cache, plan)
            return plan
    return _compute()


def build_ffmpeg_video_filter_args(
    reframe_plan: dict[str, Any],
    subtitle_filter: str | None = None,
) -> tuple[list[str], str | None]:
    """Return (ffmpeg_filter_args, map_video_label) combining reframe and optional ASS filter."""
    if reframe_plan.get("filter_type") == "none":
        if subtitle_filter:
            return ["-vf", subtitle_filter], None
        return [], None

    if reframe_plan["filter_type"] == "vf":
        vf = str(reframe_plan["vf"])
        if subtitle_filter:
            vf = f"{vf},{subtitle_filter}"
        return ["-vf", vf], None

    fc = str(reframe_plan["filter_complex"])
    if subtitle_filter:
        fc = f"{fc};[reframed]{subtitle_filter}[vout]"
        return ["-filter_complex", fc], "[vout]"
    return ["-filter_complex", fc], "[reframed]"

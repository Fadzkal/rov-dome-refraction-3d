# Copyright (c) 2026 Fadzkal Luthfi
#
# Licensed under the Apache License, Version 2.0 (see Depth-Anything-3/LICENSE).
"""Live webcam depth estimation and slow-pan 3D reconstruction service."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
import torch
import trimesh

from depth_anything_3.api import DepthAnything3
from depth_anything_3.utils.export.glb import _index_color_rgb
from depth_anything_3.utils.logger import logger
from depth_anything_3.utils.visualize import visualize_depth

DEFAULT_LIVE_MODEL = "depth-anything/DA3-SMALL"
RES_PRESETS = (224, 280, 336, 448, 504)
MAX_KEYFRAMES = 30
DEFAULT_AUTO_CAPTURE_SEC = 1.5
HUD_HEIGHT = 82


def resolve_device(device: str) -> str:
    """Resolve 'auto' device selection to 'cuda' if available, else 'cpu'."""
    if device.strip().lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def parse_source(source: str) -> tuple[int | str, bool]:
    """Parse CLI source string into (camera_index_or_path, is_camera)."""
    cleaned = source.strip()
    if cleaned.isdigit():
        return int(cleaned), True
    return source, False


def open_capture(source: str, width: int = 640, height: int = 480) -> tuple[cv2.VideoCapture, bool]:
    """Open a webcam index or video file with low-latency capture settings."""
    parsed, is_camera = parse_source(source)
    if is_camera and os.name == "nt":
        # DirectShow avoids Windows MSMF ~60s camera-open stalls on many webcams.
        cap = cv2.VideoCapture(parsed, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(parsed)
    else:
        cap = cv2.VideoCapture(parsed)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera/video source: {source}")

    if is_camera:
        if width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap, is_camera


class _LatestFrameCapture:
    """Continuously grabs frames in a background thread so inference gets the freshest frame."""

    def __init__(self, cap: cv2.VideoCapture, is_camera: bool, loop_video: bool = True):
        self._cap = cap
        self._is_camera = is_camera
        self._loop_video = loop_video
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_bgr: np.ndarray | None = None
        self._frame_id = 0
        self._error: str | None = None
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)

    def start(self) -> None:
        """Start the background capture thread."""
        self._thread.start()

    def stop(self) -> None:
        """Stop the capture thread and release the video device."""
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        self._cap.release()

    def read_latest(self) -> tuple[int, np.ndarray | None, str | None]:
        """Return (frame_id, frame_bgr_copy, error_message)."""
        with self._lock:
            frame = None if self._latest_bgr is None else self._latest_bgr.copy()
            return self._frame_id, frame, self._error

    def _reader_loop(self) -> None:
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        frame_delay = 1.0 / max(min(fps if fps and fps > 0 else 30.0, 60.0), 1.0)
        consecutive_failures = 0

        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok:
                if not self._is_camera and self._loop_video:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    with self._lock:
                        self._error = "Failed to read frames from source."
                    break
                time.sleep(0.02)
                continue

            consecutive_failures = 0
            with self._lock:
                self._latest_bgr = frame
                self._frame_id += 1

            if not self._is_camera:
                time.sleep(frame_delay)


class _DepthWorker:
    """Runs DepthAnything3 inference on the newest available frame in a worker thread."""

    def __init__(
        self,
        model: DepthAnything3,
        capture: _LatestFrameCapture,
        process_res: int,
        process_res_method: str,
        smooth_scale: bool = True,
    ):
        self._model = model
        self._capture = capture
        self._process_res = process_res
        self._process_res_method = process_res_method
        self._smooth_scale = smooth_scale

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._paused = False
        self._busy_event = threading.Event()
        self._ema_min: float | None = None
        self._ema_max: float | None = None

        self._last_frame_id = 0
        self._latest_depth_bgr: np.ndarray | None = None
        self._latest_latency_s = 0.0
        self._latest_shape: tuple[int, int] = (0, 0)
        self._inference_count = 0
        self._last_error: str | None = None
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)

    def start(self) -> None:
        """Start the depth inference worker thread."""
        self._thread.start()

    def stop(self) -> None:
        """Stop the depth inference worker thread."""
        self._stop_event.set()
        self._thread.join(timeout=5.0)

    def pause_and_wait(self) -> None:
        """Pause inference and wait for any in-flight forward pass to finish."""
        with self._lock:
            self._paused = True
        while self._busy_event.is_set() and not self._stop_event.is_set():
            time.sleep(0.02)

    def resume(self) -> None:
        """Resume live inference after a pause."""
        with self._lock:
            self._paused = False

    def set_process_res(self, process_res: int) -> None:
        """Update processing resolution and reset color-scale smoothing."""
        with self._lock:
            self._process_res = process_res
            self._ema_min = None
            self._ema_max = None

    def toggle_smooth_scale(self) -> bool:
        """Toggle temporal EMA smoothing of the depth color scale."""
        with self._lock:
            self._smooth_scale = not self._smooth_scale
            self._ema_min = None
            self._ema_max = None
            return self._smooth_scale

    def get_state(self) -> dict[str, Any]:
        """Return latest depth visualization and metrics snapshot."""
        with self._lock:
            depth = None if self._latest_depth_bgr is None else self._latest_depth_bgr.copy()
            return {
                "depth_bgr": depth,
                "latency_s": self._latest_latency_s,
                "shape": self._latest_shape,
                "count": self._inference_count,
                "process_res": self._process_res,
                "smooth_scale": self._smooth_scale,
                "error": self._last_error,
            }

    def _colorize_depth(self, depth: np.ndarray, smooth_scale: bool) -> np.ndarray:
        valid = depth > 0
        if smooth_scale and np.count_nonzero(valid) > 10:
            inv = 1.0 / depth[valid]
            curr_min, curr_max = np.percentile(inv, [2, 98])
            if self._ema_min is None or self._ema_max is None:
                self._ema_min = float(curr_min)
                self._ema_max = float(curr_max)
            else:
                alpha = 0.25
                self._ema_min = (1.0 - alpha) * self._ema_min + alpha * float(curr_min)
                self._ema_max = (1.0 - alpha) * self._ema_max + alpha * float(curr_max)
            depth_rgb = visualize_depth(depth, depth_min=self._ema_min, depth_max=self._ema_max)
        else:
            depth_rgb = visualize_depth(depth)
        return cv2.cvtColor(depth_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                paused = self._paused
                res = self._process_res
                smooth = self._smooth_scale

            if paused:
                time.sleep(0.03)
                continue

            frame_id, frame_bgr, _ = self._capture.read_latest()
            if frame_bgr is None or frame_id == self._last_frame_id:
                time.sleep(0.01)
                continue

            self._last_frame_id = frame_id
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            self._busy_event.set()
            try:
                t0 = time.perf_counter()
                pred = self._model.inference(
                    [frame_rgb],
                    process_res=res,
                    process_res_method=self._process_res_method,
                )
                latency_s = time.perf_counter() - t0
                depth_map = pred.depth[0]
                depth_bgr = self._colorize_depth(depth_map, smooth)
                with self._lock:
                    self._latest_depth_bgr = depth_bgr
                    self._latest_latency_s = latency_s
                    self._latest_shape = (int(depth_map.shape[0]), int(depth_map.shape[1]))
                    self._inference_count += 1
                    self._last_error = None
            except Exception as exc:
                logger.error(f"Live depth inference failed: {exc}")
                with self._lock:
                    self._last_error = str(exc)
            finally:
                self._busy_event.clear()


def reconstruct_keyframes(
    model: DepthAnything3,
    keyframes_rgb: list[np.ndarray],
    recon_res: int,
    process_res_method: str,
    export_dir: str,
) -> tuple[Path, Path]:
    """Run multi-view 3D reconstruction on captured keyframes and export GLB + depth maps."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path(export_dir) / f"scan_{stamp}"
    session_dir.mkdir(parents=True, exist_ok=True)
    model.inference(
        list(keyframes_rgb),
        process_res=recon_res,
        process_res_method=process_res_method,
        export_dir=str(session_dir),
        export_format="depth_vis-glb-mini_npz",
    )
    return session_dir, session_dir / "scene.glb"


def _extract_camera_apex(vertices: np.ndarray) -> np.ndarray:
    """Return the camera center apex from a frustum Path3D (appears 4 times vs 3 for corners)."""
    rounded = np.round(vertices, 5)
    _, idx, counts = np.unique(rounded, axis=0, return_index=True, return_counts=True)
    return vertices[idx[int(np.argmax(counts))]]


def _extract_camera_look_at(vertices: np.ndarray, apex: np.ndarray) -> np.ndarray:
    """Return the center of the frustum image plane (vertices distinct from apex)."""
    dists = np.linalg.norm(vertices - apex[None, :], axis=1)
    far_verts = vertices[dists > 1e-6]
    if len(far_verts) == 0:
        return apex + np.array([0.0, 0.0, -1.0], dtype=np.float64)
    unique_far = np.unique(np.round(far_verts, 5), axis=0)
    return unique_far.mean(axis=0)


def load_glb_scene_data(glb_path: Path) -> dict[str, Any]:
    """Load point cloud, camera tracking frustums, and trajectory data from a scene.glb file."""
    loaded = trimesh.load(str(glb_path))
    geom_items = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]

    point_chunks: list[np.ndarray] = []
    color_chunks: list[np.ndarray] = []
    path_geoms = [
        g for g in geom_items if isinstance(g, trimesh.path.Path3D) and len(g.vertices) >= 2
    ]

    for geom in geom_items:
        if isinstance(geom, trimesh.points.PointCloud) and len(geom.vertices) > 0:
            pts = np.asarray(geom.vertices, dtype=np.float32)
            point_chunks.append(pts)
            if (
                hasattr(geom, "colors")
                and geom.colors is not None
                and len(geom.colors) == len(geom.vertices)
            ):
                cols = np.asarray(geom.colors)
                if cols.dtype.kind == "f":
                    cols = np.clip(cols[:, :3] * 255.0, 0, 255).astype(np.uint8)
                else:
                    cols = cols[:, :3].astype(np.uint8)
            else:
                cols = np.full((len(pts), 3), 60, dtype=np.uint8)
            color_chunks.append(cols)

    if point_chunks:
        point_positions = np.concatenate(point_chunks, axis=0)
        point_colors = np.concatenate(color_chunks, axis=0)
    else:
        point_positions = np.zeros((0, 3), dtype=np.float32)
        point_colors = np.zeros((0, 3), dtype=np.uint8)

    frustum_lines: list[np.ndarray] = []
    frustum_colors: list[np.ndarray] = []
    cameras: list[dict[str, Any]] = []
    num_cams = len(path_geoms)

    for idx, path_geom in enumerate(path_geoms):
        verts = np.asarray(path_geom.vertices, dtype=np.float64)
        pairs = [[2 * k, 2 * k + 1] for k in range(len(verts) // 2)]
        if not pairs:
            continue
        rgb_u8 = _index_color_rgb(idx, num_cams).astype(np.uint8)
        apex = _extract_camera_apex(verts)
        look_at = _extract_camera_look_at(verts, apex)
        cameras.append(
            {
                "index": idx,
                "position": [float(v) for v in apex],
                "look_at": [float(v) for v in look_at],
                "color": [int(c) for c in rgb_u8],
            }
        )
        pair_indices = np.asarray(pairs, dtype=np.int64).reshape(-1)
        seg_pts = verts[pair_indices].astype(np.float32)
        frustum_lines.append(seg_pts)
        frustum_colors.append(np.tile(rgb_u8, (len(seg_pts), 1)))

    if len(cameras) >= 2:
        centers = np.asarray([c["position"] for c in cameras], dtype=np.float32)
        traj_indices = np.asarray(
            [[i, i + 1] for i in range(len(cameras) - 1)], dtype=np.int64
        ).reshape(-1)
        traj_pts = centers[traj_indices]
        traj_cols = np.tile(np.array([0, 210, 245], dtype=np.uint8), (len(traj_pts), 1))
        frustum_lines.append(traj_pts)
        frustum_colors.append(traj_cols)

    if frustum_lines:
        line_positions = np.concatenate(frustum_lines, axis=0)
        line_colors = np.concatenate(frustum_colors, axis=0)
    else:
        line_positions = np.zeros((0, 3), dtype=np.float32)
        line_colors = np.zeros((0, 3), dtype=np.uint8)

    if len(point_positions) > 0:
        sample = point_positions[:: max(len(point_positions) // 20000, 1)]
        center = np.median(sample, axis=0).astype(np.float64)
        dists = np.linalg.norm(sample - center[None, :], axis=1)
        radius = float(max(np.percentile(dists, 90), 0.1))
        y_min = float(np.percentile(sample[:, 1], 2))
    else:
        center = np.zeros(3, dtype=np.float64)
        radius = 1.0
        y_min = -0.5

    return {
        "point_positions": point_positions,
        "point_colors": point_colors,
        "line_positions": line_positions,
        "line_colors": line_colors,
        "cameras": cameras,
        "center": [float(v) for v in center],
        "radius": radius,
        "y_min": y_min,
    }


def build_open3d_geometries(glb_path: Path) -> tuple[list[Any], int]:
    """Load point cloud, camera tracking frustums, and trajectory path from a scene.glb file."""
    import open3d as o3d

    data = load_glb_scene_data(glb_path)
    geometries: list[Any] = []

    if len(data["point_positions"]) > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(data["point_positions"].astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(
            data["point_colors"].astype(np.float64) / 255.0
        )
        geometries.append(pcd)

    line_pts = data["line_positions"]
    if len(line_pts) >= 2:
        pairs = [[2 * k, 2 * k + 1] for k in range(len(line_pts) // 2)]
        line_set = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(line_pts.astype(np.float64)),
            lines=o3d.utility.Vector2iVector(pairs),
        )
        # LineSet expects one color per segment; take every second vertex color.
        seg_colors = data["line_colors"][0::2].astype(np.float64) / 255.0
        line_set.colors = o3d.utility.Vector3dVector(seg_colors)
        geometries.append(line_set)

    return geometries, len(data["cameras"])


def view_glb_in_open3d(glb_path: Path) -> None:
    """Open an exported scene.glb with point cloud and camera tracking frustums in Open3D."""
    import open3d as o3d

    geometries, num_cams = build_open3d_geometries(glb_path)
    if not geometries:
        raise RuntimeError(f"No 3D geometry found in {glb_path}")

    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name=f"Depth Anything 3 - {glb_path.name} ({num_cams} cameras tracked)",
        width=1200,
        height=760,
    )
    for geom in geometries:
        vis.add_geometry(geom)
    render_opt = vis.get_render_option()
    if render_opt is not None:
        render_opt.background_color = np.array([0.08, 0.09, 0.12], dtype=np.float64)
        render_opt.point_size = 2.5
    vis.run()
    vis.destroy_window()


def _step_resolution(current: int, delta: int) -> int:
    if current in RES_PRESETS:
        idx = RES_PRESETS.index(current)
        return RES_PRESETS[max(0, min(len(RES_PRESETS) - 1, idx + delta))]
    candidates = [r for r in RES_PRESETS if (r > current if delta > 0 else r < current)]
    if not candidates:
        return current
    return candidates[0] if delta > 0 else candidates[-1]


def _render_canvas(
    frame_bgr: np.ndarray,
    state: dict[str, Any],
    model_name: str,
    device: str,
    num_keyframes: int,
    auto_capture: bool,
    auto_interval: float,
    status_text: str,
    flash_active: bool,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    left = frame_bgr.copy()
    if flash_active:
        cv2.rectangle(left, (2, 2), (w - 3, h - 3), (0, 230, 118), 4)

    depth_bgr = state["depth_bgr"]
    if depth_bgr is None:
        right = np.zeros_like(left)
        cv2.putText(
            right,
            "Loading first depth frame...",
            (max(16, w // 6), h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )
    else:
        right = cv2.resize(depth_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    combined = np.hstack([left, right])
    canvas = cv2.copyMakeBorder(
        combined, 0, HUD_HEIGHT, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 28)
    )

    latency_s = state["latency_s"]
    fps_str = f"{(1.0 / latency_s):.1f} FPS" if latency_s > 0 else "-- FPS"
    ms_str = f"{latency_s * 1000:.0f}ms" if latency_s > 0 else "--ms"
    auto_str = f"ON ({auto_interval:.1f}s)" if auto_capture else "OFF"
    scale_str = "EMA" if state["smooth_scale"] else "Auto"
    proc_h, proc_w = state["shape"]
    res_str = f"{state['process_res']} ({proc_w}x{proc_h})" if proc_w else str(state["process_res"])

    line1 = (
        f"Model: {model_name} | Dev: {device} | Res: {res_str} | "
        f"Infer: {ms_str} ({fps_str}) | Scale: {scale_str} | "
        f"Keyframes: {num_keyframes}/{MAX_KEYFRAMES} | Auto: {auto_str}"
    )
    line2 = (
        "SPACE: Snap | A: Auto-Capture | R: Reconstruct 3D | V: View 3D | "
        "S: Save Image | +/-: Res | M: Scale | C: Clear | Q: Quit"
    )
    line3 = status_text or (f"Error: {state['error']}" if state["error"] else "Move camera slowly for sharper capture & 3D reconstruction.")

    y0 = h + 22
    cv2.putText(canvas, line1, (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (12, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (170, 205, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, line3, (12, y0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (140, 235, 175), 1, cv2.LINE_AA)
    return canvas


def run_live_cam(
    source: str = "0",
    model_dir: str = DEFAULT_LIVE_MODEL,
    device: str = "auto",
    process_res: int = 336,
    process_res_method: str = "upper_bound_resize",
    export_dir: str = "workspace/live_cam",
    recon_res: int = 504,
    auto_capture_interval: float = 0.0,
    width: int = 640,
    height: int = 480,
    display: bool = True,
    max_frames: int = 0,
) -> dict[str, Any]:
    """Run live webcam/video depth preview with slow-pan keyframe capture and 3D GLB reconstruction."""
    resolved_device = resolve_device(device)
    Path(export_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading model '{model_dir}' on device '{resolved_device}'...")
    model = DepthAnything3.from_pretrained(model_dir).to(resolved_device)
    model.eval()

    cap, is_camera = open_capture(source, width=width, height=height)
    capture = _LatestFrameCapture(cap, is_camera=is_camera, loop_video=True)
    worker = _DepthWorker(
        model=model,
        capture=capture,
        process_res=process_res,
        process_res_method=process_res_method,
        smooth_scale=True,
    )

    keyframes_rgb: list[np.ndarray] = []
    auto_interval = auto_capture_interval if auto_capture_interval > 0 else DEFAULT_AUTO_CAPTURE_SEC
    auto_capture = auto_capture_interval > 0
    last_auto_time = time.monotonic()
    flash_until = 0.0
    status_text = ""
    last_glb_path: Path | None = None
    last_session_dir: Path | None = None
    model_label = Path(model_dir).name or model_dir
    win_name = "Depth Anything 3 - Live Cam"

    capture.start()
    worker.start()
    if display:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            _, frame_bgr, cap_err = capture.read_latest()
            if cap_err:
                raise RuntimeError(cap_err)
            if frame_bgr is None:
                time.sleep(0.02)
                continue

            state = worker.get_state()
            now = time.monotonic()

            if auto_capture and len(keyframes_rgb) < MAX_KEYFRAMES and (now - last_auto_time) >= auto_interval:
                keyframes_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                last_auto_time = now
                flash_until = now + 0.25
                status_text = f"Auto-captured keyframe #{len(keyframes_rgb)}"

            if max_frames > 0 and state["count"] >= max_frames:
                if keyframes_rgb and last_glb_path is None:
                    worker.pause_and_wait()
                    last_session_dir, last_glb_path = reconstruct_keyframes(
                        model, keyframes_rgb, recon_res, process_res_method, export_dir
                    )
                    worker.resume()
                break

            if not display:
                time.sleep(0.02)
                continue

            canvas = _render_canvas(
                frame_bgr=frame_bgr,
                state=state,
                model_name=model_label,
                device=resolved_device,
                num_keyframes=len(keyframes_rgb),
                auto_capture=auto_capture,
                auto_interval=auto_interval,
                status_text=status_text,
                flash_active=now < flash_until,
            )
            cv2.imshow(win_name, canvas)

            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" "):
                if len(keyframes_rgb) < MAX_KEYFRAMES:
                    keyframes_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                    flash_until = now + 0.25
                    status_text = f"Captured keyframe #{len(keyframes_rgb)}"
                else:
                    status_text = f"Max {MAX_KEYFRAMES} keyframes reached (press R to reconstruct or C to clear)."
            elif key in (ord("a"), ord("A")):
                auto_capture = not auto_capture
                last_auto_time = now
                status_text = f"Auto-capture {'ENABLED' if auto_capture else 'DISABLED'} ({auto_interval:.1f}s)"
            elif key in (ord("c"), ord("C")):
                keyframes_rgb.clear()
                status_text = "Cleared captured keyframes."
            elif key in (ord("+"), ord("="), ord("]")):
                new_res = _step_resolution(state["process_res"], 1)
                worker.set_process_res(new_res)
                status_text = f"Resolution set to {new_res}px"
            elif key in (ord("-"), ord("_"), ord("[")):
                new_res = _step_resolution(state["process_res"], -1)
                worker.set_process_res(new_res)
                status_text = f"Resolution set to {new_res}px"
            elif key in (ord("m"), ord("M")):
                smooth = worker.toggle_smooth_scale()
                status_text = f"Depth color scale: {'EMA smooth' if smooth else 'Per-frame auto'}"
            elif key in (ord("s"), ord("S")):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                snap_path = Path(export_dir) / f"snapshot_{stamp}.jpg"
                cv2.imwrite(str(snap_path), canvas)
                status_text = f"Saved snapshot: {snap_path}"
                print(status_text)
            elif key in (ord("r"), ord("R")):
                if not keyframes_rgb:
                    keyframes_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                busy_canvas = _render_canvas(
                    frame_bgr,
                    state,
                    model_label,
                    resolved_device,
                    len(keyframes_rgb),
                    auto_capture,
                    auto_interval,
                    f"Reconstructing 3D from {len(keyframes_rgb)} keyframes... please wait.",
                    False,
                )
                cv2.imshow(win_name, busy_canvas)
                cv2.waitKey(1)
                worker.pause_and_wait()
                try:
                    last_session_dir, last_glb_path = reconstruct_keyframes(
                        model, keyframes_rgb, recon_res, process_res_method, export_dir
                    )
                    status_text = f"3D saved: {last_glb_path} (press V to view)"
                    print(status_text)
                finally:
                    worker.resume()
            elif key in (ord("v"), ord("V")):
                if last_glb_path and last_glb_path.exists():
                    worker.pause_and_wait()
                    try:
                        view_glb_in_open3d(last_glb_path)
                        status_text = f"Viewed {last_glb_path.name}"
                    except Exception as exc:
                        status_text = f"3D viewer error: {exc}"
                        print(status_text)
                    finally:
                        worker.resume()
                else:
                    status_text = "No 3D scene yet — capture frames (SPACE/A) and press R first."
    finally:
        worker.stop()
        capture.stop()
        if display:
            cv2.destroyAllWindows()

    final_state = worker.get_state()
    return {
        "frames_inferred": final_state["count"],
        "captured_count": len(keyframes_rgb),
        "session_dir": str(last_session_dir) if last_session_dir else None,
        "glb_path": str(last_glb_path) if last_glb_path else None,
    }

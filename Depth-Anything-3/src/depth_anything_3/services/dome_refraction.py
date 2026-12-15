# Copyright (c) 2026 Fadzkal Luthfi
#
# Licensed under the Apache License, Version 2.0 (see Depth-Anything-3/LICENSE).
"""Physical 3-media dome-port refraction correction and DA3-SMALL 3D reconstruction pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime
import glob
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from depth_anything_3.api import DepthAnything3
from depth_anything_3.services.live_cam import resolve_device
from depth_anything_3.utils.export.glb import export_to_glb
from depth_anything_3.utils.logger import logger

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv")

# COLMAP / Calibmar base camera parameter counts before the 8 dome-port parameters:
# [cd_x, cd_y, cd_z, dome_radius, thickness, n_air, n_glass, n_water]
_CAMERA_MODEL_BASE_LEN = {
    "SIMPLE_PINHOLE": 3,  # f, cx, cy
    "PINHOLE": 4,         # fx, fy, cx, cy
    "SIMPLE_RADIAL": 4,   # f, cx, cy, k1
    "RADIAL": 5,          # f, cx, cy, k1, k2
    "OPENCV": 8,          # fx, fy, cx, cy, k1, k2, p1, p2
    "OPENCV_FISHEYE": 8,  # fx, fy, cx, cy, k1, k2, k3, k4
}


@dataclass(frozen=True)
class DomePortCalibration:
    """Camera intrinsics, lens distortion, and physical dome-port geometry."""

    image_width: int
    image_height: int
    fx: float
    fy: float
    cx: float
    cy: float
    camera_model: str = "OPENCV"
    dist_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    dome_center_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dome_radius_inner_m: float = 0.051
    dome_thickness_m: float = 0.004
    n_air: float = 1.000
    n_glass: float = 1.490
    n_water: float = 1.333
    nominal_z_m: float = 1.0
    notes: str = ""

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError(f"Invalid image dimensions: {self.image_width}x{self.image_height}")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError(f"Focal lengths must be positive, got fx={self.fx}, fy={self.fy}")
        model_key = self.camera_model.upper()
        if model_key not in _CAMERA_MODEL_BASE_LEN:
            raise ValueError(f"Unsupported camera_model: {self.camera_model}")
        if self.dome_radius_inner_m <= 0:
            raise ValueError(f"dome_radius_inner_m must be > 0, got {self.dome_radius_inner_m}")
        if self.dome_thickness_m < 0:
            raise ValueError(f"dome_thickness_m must be >= 0, got {self.dome_thickness_m}")
        cd_norm = float(np.linalg.norm(self.dome_center_m))
        if cd_norm >= self.dome_radius_inner_m:
            raise ValueError(
                f"Camera center must lie inside inner dome radius: ||C_d||={cd_norm:.4f} >= "
                f"R_in={self.dome_radius_inner_m:.4f}"
            )
        if self.n_air <= 0 or self.n_glass <= 0 or self.n_water <= 0:
            raise ValueError("Refractive indices (n_air, n_glass, n_water) must be positive")
        if self.nominal_z_m <= self.dome_center_m[2] + self.dome_radius_outer_m:
            raise ValueError(
                f"nominal_z_m ({self.nominal_z_m}) must exceed dome front apex "
                f"({self.dome_center_m[2] + self.dome_radius_outer_m:.4f})"
            )

    @property
    def dome_radius_outer_m(self) -> float:
        """Outer dome radius in meters."""
        return self.dome_radius_inner_m + self.dome_thickness_m

    @property
    def K_air(self) -> np.ndarray:
        """Return the 3x3 pinhole intrinsic matrix of the lens in air."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def opencv_dist_coeffs(self) -> np.ndarray:
        """Return lens distortion vector formatted for OpenCV projectPoints/fisheye."""
        d = [float(v) for v in self.dist_coeffs]
        model_key = self.camera_model.upper()
        if model_key in ("PINHOLE", "SIMPLE_PINHOLE"):
            return np.zeros(4, dtype=np.float64)
        if model_key == "OPENCV_FISHEYE":
            padded = (d + [0.0, 0.0, 0.0, 0.0])[:4]
            return np.array(padded, dtype=np.float64)
        if len(d) < 4:
            d = d + [0.0] * (4 - len(d))
        elif len(d) not in (4, 5, 8, 12, 14):
            d = d[:5]
        return np.array(d, dtype=np.float64)

    def scaled_to(self, target_width: int, target_height: int) -> "DomePortCalibration":
        """Scale intrinsic pixel parameters proportionally to a target image size."""
        if target_width == self.image_width and target_height == self.image_height:
            return self
        sx = target_width / float(self.image_width)
        sy = target_height / float(self.image_height)
        if abs(sx - sy) / max(sx, sy) > 0.02:
            logger.warn(
                f"Calibration aspect ratio ({self.image_width}x{self.image_height}) differs "
                f"from input frame ({target_width}x{target_height}); verify sensor crop."
            )
        return DomePortCalibration(
            image_width=int(target_width),
            image_height=int(target_height),
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            camera_model=self.camera_model,
            dist_coeffs=self.dist_coeffs,
            dome_center_m=self.dome_center_m,
            dome_radius_inner_m=self.dome_radius_inner_m,
            dome_thickness_m=self.dome_thickness_m,
            n_air=self.n_air,
            n_glass=self.n_glass,
            n_water=self.n_water,
            nominal_z_m=self.nominal_z_m,
            notes=self.notes,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration to a JSON-friendly dictionary."""
        data = asdict(self)
        data["dome_radius_outer_m"] = self.dome_radius_outer_m
        data["dist_coeffs"] = list(self.dist_coeffs)
        data["dome_center_m"] = list(self.dome_center_m)
        return data

    def to_json(self, path: str | Path) -> Path:
        """Save calibration as a formatted JSON file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DomePortCalibration":
        """Construct DomePortCalibration from a dictionary (supports inner or outer radius)."""
        thickness = float(data.get("dome_thickness_m", 0.004))
        if "dome_radius_inner_m" in data:
            r_in = float(data["dome_radius_inner_m"])
        elif "dome_radius_outer_m" in data:
            r_in = float(data["dome_radius_outer_m"]) - thickness
        else:
            r_in = 0.051
        return cls(
            image_width=int(data["image_width"]),
            image_height=int(data["image_height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            camera_model=str(data.get("camera_model", "OPENCV")).upper(),
            dist_coeffs=tuple(float(v) for v in data.get("dist_coeffs", (0.0, 0.0, 0.0, 0.0))),
            dome_center_m=tuple(float(v) for v in data.get("dome_center_m", (0.0, 0.0, 0.0))),
            dome_radius_inner_m=r_in,
            dome_thickness_m=thickness,
            n_air=float(data.get("n_air", 1.000)),
            n_glass=float(data.get("n_glass", 1.490)),
            n_water=float(data.get("n_water", 1.333)),
            nominal_z_m=float(data.get("nominal_z_m", 1.0)),
            notes=str(data.get("notes", "")),
        )

    @classmethod
    def from_calibmar_cameras_txt(
        cls,
        path: str | Path,
        camera_id: int | None = None,
        radius_type: str = "inner",
        nominal_z_m: float = 1.0,
    ) -> "DomePortCalibration":
        """Parse a Calibmar / Refractive-COLMAP cameras.txt dome-port camera entry."""
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        candidates: list[list[str]] = []
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if camera_id is None or int(parts[0]) == camera_id:
                candidates.append(parts)

        if not candidates:
            raise ValueError(f"No matching camera entry found in Calibmar file: {path}")

        parts = candidates[0]
        model_name = parts[1].upper()
        width, height = int(parts[2]), int(parts[3])
        params = [float(v) for v in parts[4:]]

        base_len = _CAMERA_MODEL_BASE_LEN.get(model_name)
        if base_len is None:
            raise ValueError(f"Unsupported COLMAP/Calibmar camera model '{model_name}' in {path}")
        if len(params) < base_len + 8:
            raise ValueError(
                f"Expected at least {base_len + 8} params ({model_name} + 8 dome params), "
                f"got {len(params)} in {path}"
            )

        base_params = params[:base_len]
        refrac_params = params[base_len : base_len + 8]

        if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = base_params[0]
            cx, cy = base_params[1], base_params[2]
            dist = tuple(base_params[3:])
        else:
            fx, fy, cx, cy = base_params[:4]
            dist = tuple(base_params[4:])

        cd_x, cd_y, cd_z, radius, thickness, n_air, n_glass, n_water = refrac_params
        r_in = radius if radius_type == "inner" else (radius - thickness)
        return cls(
            image_width=width,
            image_height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            camera_model=model_name,
            dist_coeffs=dist,
            dome_center_m=(cd_x, cd_y, cd_z),
            dome_radius_inner_m=r_in,
            dome_thickness_m=thickness,
            n_air=n_air,
            n_glass=n_glass,
            n_water=n_water,
            nominal_z_m=nominal_z_m,
            notes=f"Imported from {Path(path).name} ({model_name}, camera_id={parts[0]})",
        )


def load_calibration(
    path: str | Path,
    *,
    radius_type: str = "inner",
    nominal_z_m: float | None = None,
) -> DomePortCalibration:
    """Load DomePortCalibration from a .json config or a Calibmar .txt file."""
    cal_path = Path(path)
    if not cal_path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {cal_path}")

    if cal_path.suffix.lower() == ".json":
        data = json.loads(cal_path.read_text(encoding="utf-8"))
        if nominal_z_m is not None:
            data["nominal_z_m"] = float(nominal_z_m)
        return DomePortCalibration.from_dict(data)

    if cal_path.suffix.lower() == ".txt":
        return DomePortCalibration.from_calibmar_cameras_txt(
            cal_path,
            radius_type=radius_type,
            nominal_z_m=1.0 if nominal_z_m is None else float(nominal_z_m),
        )

    raise ValueError(f"Unsupported calibration file extension: {cal_path.suffix}")


def snell_refract(
    d_in: np.ndarray,
    normal: np.ndarray,
    n1: float,
    n2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized 3D Snell refraction across an interface with outward normal.

    ``normal`` must point from the incoming medium into the destination medium so that
    ``dot(d_in, normal) >= 0`` for forward-crossing rays.
    """
    r = float(n1) / float(n2)
    c = np.sum(d_in * normal, axis=-1, keepdims=True)
    disc = 1.0 - (r * r) * (1.0 - c * c)
    valid = (disc[..., 0] > 0.0) & (c[..., 0] > 0.0)
    safe_disc = np.maximum(disc, 0.0)
    d_out = r * d_in + (np.sqrt(safe_disc) - r * c) * normal
    norm = np.linalg.norm(d_out, axis=-1, keepdims=True)
    d_out = d_out / np.maximum(norm, 1e-12)
    return d_out, valid


def intersect_sphere_from_inside(
    origin: np.ndarray,
    direction: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect unit rays starting inside a sphere with the forward sphere shell."""
    oc = origin - center
    b = np.sum(oc * direction, axis=-1, keepdims=True)
    c = np.sum(oc * oc, axis=-1, keepdims=True) - float(radius) ** 2
    disc = b * b - c
    valid = disc[..., 0] >= 0.0
    t = -b + np.sqrt(np.maximum(disc, 0.0))
    valid &= t[..., 0] > 0.0
    return origin + t * direction, valid


def trace_air_rays_through_dome(
    d_air: np.ndarray,
    calib: DomePortCalibration,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace unit air rays through the 3-media spherical dome port into water.

    Returns ``(P_exit, d_water, valid_mask)`` in camera coordinates (meters).
    """
    d_unit = d_air / np.maximum(np.linalg.norm(d_air, axis=-1, keepdims=True), 1e-12)
    origin = np.zeros_like(d_unit)
    center = np.asarray(calib.dome_center_m, dtype=np.float64).reshape((1,) * (d_unit.ndim - 1) + (3,))

    p_in, valid_1 = intersect_sphere_from_inside(origin, d_unit, center, calib.dome_radius_inner_m)
    n1 = (p_in - center) / calib.dome_radius_inner_m

    if calib.dome_thickness_m > 1e-9:
        d_glass, valid_r1 = snell_refract(d_unit, n1, calib.n_air, calib.n_glass)
        p_out, valid_2 = intersect_sphere_from_inside(
            p_in, d_glass, center, calib.dome_radius_outer_m
        )
        n2 = (p_out - center) / calib.dome_radius_outer_m
        d_water, valid_r2 = snell_refract(d_glass, n2, calib.n_glass, calib.n_water)
        valid = valid_1 & valid_r1 & valid_2 & valid_r2
        return p_out, d_water, valid

    # Degenerate zero-thickness shell: single air -> water spherical interface.
    d_water, valid_r = snell_refract(d_unit, n1, calib.n_air, calib.n_water)
    return p_in, d_water, valid_1 & valid_r


def _project_normalized_air_to_raw_pixels(
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    calib: DomePortCalibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Project undistorted normalized camera coordinates through real lens distortion."""
    shape_hw = x_norm.shape
    pts_3d = np.stack([x_norm, y_norm, np.ones_like(x_norm)], axis=-1).reshape(-1, 1, 3)
    rvec = np.zeros(3, dtype=np.float64)
    tvec = np.zeros(3, dtype=np.float64)

    if calib.camera_model.upper() == "OPENCV_FISHEYE":
        pts_2d, _ = cv2.fisheye.projectPoints(
            pts_3d, rvec, tvec, calib.K_air, calib.opencv_dist_coeffs
        )
    else:
        pts_2d, _ = cv2.projectPoints(
            pts_3d, rvec, tvec, calib.K_air, calib.opencv_dist_coeffs
        )

    uv = pts_2d.reshape(*shape_hw, 2)
    return uv[..., 0], uv[..., 1]


def _raw_pixels_to_normalized_air(
    u_raw: np.ndarray,
    v_raw: np.ndarray,
    calib: DomePortCalibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Map raw sensor pixels back to undistorted normalized air coordinates."""
    shape_hw = u_raw.shape
    pts = np.stack([u_raw, v_raw], axis=-1).reshape(-1, 1, 2).astype(np.float64)
    if calib.camera_model.upper() == "OPENCV_FISHEYE":
        undist = cv2.fisheye.undistortPoints(pts, calib.K_air, calib.opencv_dist_coeffs)
    else:
        undist = cv2.undistortPoints(pts, calib.K_air, calib.opencv_dist_coeffs)
    xy = undist.reshape(*shape_hw, 2)
    return xy[..., 0], xy[..., 1]


def render_synthetic_dome_image(
    texture_bgr: np.ndarray,
    texture_phys_width_m: float,
    calib: DomePortCalibration,
    z_plane_m: float,
) -> np.ndarray:
    """Forward-simulate how a decentered, lens-distorted dome camera views a planar target."""
    w, h = calib.image_width, calib.image_height
    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x_n, y_n = _raw_pixels_to_normalized_air(u_grid, v_grid, calib)
    d_air = np.stack([x_n, y_n, np.ones_like(x_n)], axis=-1)

    p_exit, d_water, valid = trace_air_rays_through_dome(d_air, calib)
    denom = np.where(np.abs(d_water[..., 2]) > 1e-6, d_water[..., 2], 1e-6)
    t_w = (float(z_plane_m) - p_exit[..., 2]) / denom
    valid &= (t_w > 0.0) & (d_water[..., 2] > 0.0)

    x_w = p_exit[..., 0] + t_w * d_water[..., 0]
    y_w = p_exit[..., 1] + t_w * d_water[..., 1]

    tex_h, tex_w = texture_bgr.shape[:2]
    phys_h = texture_phys_width_m * (tex_h / float(tex_w))
    map_tx = ((x_w / texture_phys_width_m) + 0.5) * tex_w
    map_ty = ((y_w / phys_h) + 0.5) * tex_h
    map_tx = np.where(valid, map_tx, -1.0).astype(np.float32)
    map_ty = np.where(valid, map_ty, -1.0).astype(np.float32)

    return cv2.remap(
        texture_bgr,
        map_tx,
        map_ty,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(20, 20, 20),
    )


class DomeRectifier:
    """Precomputed cv2.remap lookup table that unwarps dome refraction + lens distortion."""

    def __init__(
        self,
        calib: DomePortCalibration,
        *,
        z_ref_m: float | None = None,
        crop_margin_pct: float = 5.0,
        virtual_focal_scale: float = 1.0,
        n_iter: int = 25,
    ) -> None:
        self.calib = calib
        self.z_ref_m = float(calib.nominal_z_m if z_ref_m is None else z_ref_m)
        self.crop_margin_pct = float(crop_margin_pct)
        self.virtual_focal_scale = float(virtual_focal_scale)
        if not (0.0 <= self.crop_margin_pct < 35.0):
            raise ValueError(f"crop_margin_pct must be in [0, 35), got {crop_margin_pct}")
        if self.virtual_focal_scale <= 0.0:
            raise ValueError(f"virtual_focal_scale must be > 0, got {virtual_focal_scale}")

        front_apex = calib.dome_center_m[2] + calib.dome_radius_outer_m
        if self.z_ref_m <= front_apex + 0.01:
            raise ValueError(
                f"z_ref_m ({self.z_ref_m} m) must be in front of dome apex ({front_apex:.4f} m)"
            )

        t0 = time.perf_counter()
        self._build_lookup_table(n_iter=n_iter)
        self.lut_compute_s = time.perf_counter() - t0

    def _build_lookup_table(self, n_iter: int) -> None:
        calib = self.calib
        w, h = calib.image_width, calib.image_height
        f_v = 0.5 * (calib.fx + calib.fy) * self.virtual_focal_scale
        cx_v, cy_v = calib.cx, calib.cy

        u_v, v_v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        x_n = (u_v - cx_v) / f_v
        y_n = (v_v - cy_v) / f_v

        max_res = float("inf")
        valid_ray = np.ones((h, w), dtype=bool)
        for _ in range(max(1, n_iter)):
            d_air = np.stack([x_n, y_n, np.ones_like(x_n)], axis=-1)
            p_exit, d_water, step_valid = trace_air_rays_through_dome(d_air, calib)
            denom = np.where(np.abs(d_water[..., 2]) > 1e-6, d_water[..., 2], 1e-6)
            t_w = (self.z_ref_m - p_exit[..., 2]) / denom
            valid_ray = step_valid & (t_w > 0.0) & (d_water[..., 2] > 0.05)

            x_w = p_exit[..., 0] + t_w * d_water[..., 0]
            y_w = p_exit[..., 1] + t_w * d_water[..., 1]
            u_proj = f_v * (x_w / self.z_ref_m) + cx_v
            v_proj = f_v * (y_w / self.z_ref_m) + cy_v

            du = np.where(valid_ray, u_v - u_proj, 0.0)
            dv = np.where(valid_ray, v_v - v_proj, 0.0)
            res = np.hypot(du, dv)
            interior_res = res[valid_ray]
            max_res = float(np.percentile(interior_res, 99.5)) if interior_res.size else float("inf")
            if max_res < 1e-4:
                break

            # Clamp step updates at grazing edges so solver remains monotone.
            du = np.clip(du, -40.0, 40.0)
            dv = np.clip(dv, -40.0, 40.0)
            x_n += 0.85 * (du / f_v)
            y_n += 0.85 * (dv / f_v)

        map_x_full, map_y_full = _project_normalized_air_to_raw_pixels(x_n, y_n, calib)
        in_bounds = (
            valid_ray
            & np.isfinite(map_x_full)
            & np.isfinite(map_y_full)
            & (map_x_full >= 0.0)
            & (map_x_full <= w - 1.0)
            & (map_y_full >= 0.0)
            & (map_y_full <= h - 1.0)
        )

        margin_x = int(round(w * (self.crop_margin_pct / 100.0)))
        margin_y = int(round(h * (self.crop_margin_pct / 100.0)))
        x0, x1 = margin_x, max(margin_x + 16, w - margin_x)
        y0, y1 = margin_y, max(margin_y + 16, h - margin_y)

        self.crop_box = (x0, y0, x1, y1)
        self.output_width = x1 - x0
        self.output_height = y1 - y0

        cropped_valid = in_bounds[y0:y1, x0:x1]
        self.valid_mask = cropped_valid
        self.valid_pixel_ratio = float(np.mean(cropped_valid))

        # Mark invalid boundary pixels cleanly out-of-range for BORDER_CONSTANT filling.
        mx_crop = np.where(cropped_valid, map_x_full[y0:y1, x0:x1], -2.0).astype(np.float32)
        my_crop = np.where(cropped_valid, map_y_full[y0:y1, x0:x1], -2.0).astype(np.float32)
        self.map_x = np.ascontiguousarray(mx_crop)
        self.map_y = np.ascontiguousarray(my_crop)

        self.lut_residual_p995_px = max_res
        self.K_virtual = np.array(
            [
                [f_v, 0.0, cx_v - x0],
                [0.0, f_v, cy_v - y0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def rectify(
        self,
        image_bgr: np.ndarray,
        *,
        interpolation: int = cv2.INTER_CUBIC,
        border_value: tuple[int, int, int] = (0, 0, 0),
    ) -> np.ndarray:
        """Rectify a raw dome-port frame into the cropped virtual pinhole space."""
        h_in, w_in = image_bgr.shape[:2]
        if (w_in, h_in) != (self.calib.image_width, self.calib.image_height):
            raise ValueError(
                f"Input frame size {w_in}x{h_in} does not match rectifier "
                f"{self.calib.image_width}x{self.calib.image_height}"
            )
        return cv2.remap(
            image_bgr,
            self.map_x,
            self.map_y,
            interpolation=interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value,
        )

    def crop_raw_matched(self, image_bgr: np.ndarray) -> np.ndarray:
        """Apply only the same boundary crop box without refraction correction (optional helper)."""
        x0, y0, x1, y1 = self.crop_box
        return image_bgr[y0:y1, x0:x1].copy()

    def compute_displacement_fields(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute pixel shift fields (dx, dy, magnitude_px) from virtual target to raw source."""
        x0, y0, x1, y1 = self.crop_box
        u_v, v_v = np.meshgrid(
            np.arange(x0, x1, dtype=np.float64),
            np.arange(y0, y1, dtype=np.float64),
        )
        dx = np.where(self.valid_mask, self.map_x.astype(np.float64) - u_v, 0.0)
        dy = np.where(self.valid_mask, self.map_y.astype(np.float64) - v_v, 0.0)
        mag = np.hypot(dx, dy)
        return dx, dy, mag

    def warp_stats_dict(self) -> dict[str, Any]:
        """Summarize quantitative pixel displacement & FOV stats of the Inverse LUT."""
        _, _, mag = self.compute_displacement_fields()
        valid_mag = mag[self.valid_mask]
        x0, y0, _, _ = self.crop_box
        h_out, w_out = self.output_height, self.output_width

        # Measure shift near optical center and at inner corners using small 5x5 patches.
        cx_loc = int(np.clip(round(self.calib.cx - x0), 0, max(0, w_out - 1)))
        cy_loc = int(np.clip(round(self.calib.cy - y0), 0, max(0, h_out - 1)))
        c_patch = mag[max(0, cy_loc - 2) : cy_loc + 3, max(0, cx_loc - 2) : cx_loc + 3]
        shift_center = float(np.median(c_patch)) if c_patch.size else 0.0

        pad = max(2, min(8, h_out // 20, w_out // 20))
        corner_patches = [
            mag[0:pad, 0:pad],
            mag[0:pad, max(0, w_out - pad) : w_out],
            mag[max(0, h_out - pad) : h_out, 0:pad],
            mag[max(0, h_out - pad) : h_out, max(0, w_out - pad) : w_out],
        ]
        corner_vals = [float(np.mean(p)) for p in corner_patches if p.size]
        shift_corners = float(np.mean(corner_vals)) if corner_vals else 0.0

        fx_air = 0.5 * (float(self.calib.fx) + float(self.calib.fy))
        fx_v = float(self.K_virtual[0, 0])
        fov_air_x = math.degrees(2.0 * math.atan(self.calib.image_width / (2.0 * fx_air)))
        fov_air_y = math.degrees(2.0 * math.atan(self.calib.image_height / (2.0 * fx_air)))
        fov_v_x = math.degrees(2.0 * math.atan(self.output_width / (2.0 * fx_v)))
        fov_v_y = math.degrees(2.0 * math.atan(self.output_height / (2.0 * fx_v)))

        if valid_mag.size == 0:
            s_min = s_mean = s_med = s_p90 = s_p95 = s_max = 0.0
        else:
            s_min = float(np.min(valid_mag))
            s_mean = float(np.mean(valid_mag))
            s_med = float(np.median(valid_mag))
            s_p90 = float(np.percentile(valid_mag, 90))
            s_p95 = float(np.percentile(valid_mag, 95))
            s_max = float(np.max(valid_mag))

        return {
            "shift_min_px": round(s_min, 2),
            "shift_center_px": round(shift_center, 2),
            "shift_mean_px": round(s_mean, 2),
            "shift_median_px": round(s_med, 2),
            "shift_p90_px": round(s_p90, 2),
            "shift_p95_px": round(s_p95, 2),
            "shift_corners_mean_px": round(shift_corners, 2),
            "shift_max_px": round(s_max, 2),
            "focal_air_px": round(fx_air, 2),
            "focal_virtual_px": round(fx_v, 2),
            "fov_air_deg": [round(fov_air_x, 2), round(fov_air_y, 2)],
            "fov_virtual_deg": [round(fov_v_x, 2), round(fov_v_y, 2)],
        }

    def metadata_dict(self) -> dict[str, Any]:
        """Return summary statistics of the precomputed virtual pinhole mapping."""
        stats = self.warp_stats_dict()
        return {
            "z_ref_m": self.z_ref_m,
            "crop_margin_pct": self.crop_margin_pct,
            "virtual_focal_scale": self.virtual_focal_scale,
            "crop_box_xyxy": list(self.crop_box),
            "input_size_wh": [self.calib.image_width, self.calib.image_height],
            "output_size_wh": [self.output_width, self.output_height],
            "K_virtual": self.K_virtual.tolist(),
            "fov_virtual_deg": stats["fov_virtual_deg"],
            "valid_pixel_ratio": round(self.valid_pixel_ratio, 6),
            "lut_residual_p995_px": round(self.lut_residual_p995_px, 6),
            "lut_compute_s": round(self.lut_compute_s, 4),
            "warp_stats": stats,
        }


def save_comparison_preview(
    raw_bgr: np.ndarray,
    rectified_bgr: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Save a side-by-side preview of raw (Air-0) vs rectified (Air-1) frames with grid overlay."""
    h_out, w_out = rectified_bgr.shape[:2]
    raw_resized = cv2.resize(raw_bgr, (w_out, h_out), interpolation=cv2.INTER_AREA)

    left = raw_resized.copy()
    right = rectified_bgr.copy()
    for panel in (left, right):
        for step_y in range(h_out // 6, h_out, h_out // 6):
            cv2.line(panel, (0, step_y), (w_out, step_y), (0, 220, 120), 1, cv2.LINE_AA)
        for step_x in range(w_out // 6, w_out, w_out // 6):
            cv2.line(panel, (step_x, 0), (step_x, h_out), (0, 220, 120), 1, cv2.LINE_AA)

    cv2.putText(left, "Air-0: Raw Dome", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(
        right, "Air-1: Dome Corrected", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 140), 2
    )
    combined = np.hstack([left, right])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), combined)
    return out


def _draw_quiver_grid(
    ax: Any,
    dx: np.ndarray,
    dy: np.ndarray,
    mag: np.ndarray,
    *,
    arrow_color: str = "#ffffff",
) -> None:
    """Overlay normalized subsampled displacement vector arrows cleanly onto an image axis."""
    h_out, w_out = mag.shape[:2]
    step_y = max(1, h_out // 11)
    step_x = max(1, w_out // 15)
    yy, xx = np.mgrid[step_y // 2 : h_out : step_y, step_x // 2 : w_out : step_x]
    u_vec = dx[yy, xx]
    v_vec = dy[yy, xx]
    max_len = float(np.max(mag)) if mag.size else 1.0
    # Scale longest arrow to fit cleanly within one grid cell without overlapping neighbors.
    cell_px = float(min(step_x, step_y))
    scale_val = max(max_len, 1e-6) / (0.82 * cell_px)
    ax.quiver(
        xx,
        yy,
        u_vec,
        v_vec,
        color=arrow_color,
        alpha=0.90,
        angles="xy",
        scale_units="xy",
        scale=scale_val,
        width=0.0038,
        headwidth=3.6,
        headlength=4.2,
    )


def save_lut_warp_visualization(
    rectifier: DomeRectifier,
    *,
    heatmap_png: str | Path,
    analysis_png: str | Path | None = None,
    raw_bgr: np.ndarray | None = None,
    rect_ms_per_frame: float | None = None,
    run_title: str = "",
) -> dict[str, Any]:
    """Export standalone Inverse LUT quiver heatmap and optional 3-panel optical analysis chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dx, dy, mag = rectifier.compute_displacement_fields()
    stats = rectifier.warp_stats_dict()

    heatmap_path = Path(heatmap_png)
    heatmap_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Standalone crisp heatmap + quiver vector plot
    fig, ax = plt.subplots(figsize=(7.6, 4.1), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    im = ax.imshow(mag, cmap="turbo", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
    cbar.set_label("Pergeseran Koreksi (piksel)", fontsize=9.0, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.0)
    _draw_quiver_grid(ax, dx, dy, mag, arrow_color="#ffffff")

    title_sfx = f" — {run_title}" if run_title else ""
    ax.set_title(
        f"Peta Pergeseran Tiap Piksel (Inverse LUT){title_sfx}",
        fontsize=11.0,
        fontweight="bold",
        color="#0f172a",
        pad=8,
    )
    ax.set_xlabel(
        f"Min: {stats['shift_min_px']:.2f} px  |  Median: {stats['shift_median_px']:.2f} px  |  "
        f"Maks: {stats['shift_max_px']:.2f} px  •  Residu LUT p99,5: {rectifier.lut_residual_p995_px:.1e} px",
        fontsize=8.5,
        color="#334155",
        labelpad=6,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout(pad=0.45)
    fig.savefig(heatmap_path, dpi=220, facecolor="#ffffff")
    plt.close(fig)

    out_info: dict[str, Any] = {"heatmap_png": str(heatmap_path), "stats": stats}

    # 2. Comprehensive 3-panel thesis analysis figure (Heatmap + Overlay on Frame + Bar Data)
    if analysis_png is not None:
        analysis_path = Path(analysis_png)
        analysis_path.parent.mkdir(parents=True, exist_ok=True)

        fig2, axes = plt.subplots(
            1, 3, figsize=(15.4, 4.8), dpi=220, gridspec_kw={"width_ratios": [1.18, 1.08, 1.05]}
        )
        fig2.patch.set_facecolor("#ffffff")
        fig2.suptitle(
            f"Analisis Kuantitatif Koreksi Refraksi Dome Port (Inverse LUT){title_sfx}",
            fontsize=12.5,
            fontweight="bold",
            color="#0f172a",
            y=0.98,
        )

        # Panel A: Heatmap + white arrows
        im_a = axes[0].imshow(mag, cmap="turbo", aspect="auto")
        cb_a = fig2.colorbar(im_a, ax=axes[0], fraction=0.045, pad=0.025)
        cb_a.set_label("Pergeseran (px)", fontsize=8.5, fontweight="bold")
        cb_a.ax.tick_params(labelsize=7.5)
        _draw_quiver_grid(axes[0], dx, dy, mag, arrow_color="#ffffff")
        axes[0].set_title("Peta Panah Koreksi Piksel", fontsize=10.0, fontweight="bold")
        axes[0].set_xticks([])
        axes[0].set_yticks([])

        # Panel B: Raw underwater sample frame overlaid with pixel correction vectors
        if raw_bgr is not None:
            raw_matched = rectifier.crop_raw_matched(
                cv2.resize(
                    raw_bgr,
                    (rectifier.calib.image_width, rectifier.calib.image_height),
                    interpolation=cv2.INTER_AREA,
                )
            )
            raw_rgb = cv2.cvtColor(raw_matched, cv2.COLOR_BGR2RGB)
            axes[1].imshow(raw_rgb, aspect="auto")
            _draw_quiver_grid(axes[1], dx, dy, mag, arrow_color="#fde047")
            axes[1].set_title("Arah Koreksi pada Frame Asli (Air-0)", fontsize=10.0, fontweight="bold")
            axes[1].set_xticks([])
            axes[1].set_yticks([])
        else:
            # Radial shift curve fallback if no raw frame was supplied
            x0, y0, x1, y1 = rectifier.crop_box
            u_v, v_v = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            rad = np.hypot(u_v - rectifier.calib.cx, v_v - rectifier.calib.cy)[rectifier.valid_mask]
            vals = mag[rectifier.valid_mask]
            bins = np.linspace(0.0, float(np.max(rad)) + 1e-6, 18)
            centers_r, mean_s = [], []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                m_bin = (rad >= b0) & (rad < b1)
                if np.any(m_bin):
                    centers_r.append(0.5 * (b0 + b1))
                    mean_s.append(float(np.mean(vals[m_bin])))
            axes[1].plot(centers_r, mean_s, marker="o", linewidth=2.2, color="#0284c7")
            axes[1].fill_between(centers_r, mean_s, color="#bae6fd", alpha=0.45)
            axes[1].set_title("Profil Pergeseran dari Pusat ke Tepi", fontsize=10.0, fontweight="bold")
            axes[1].set_xlabel("Jarak dari Pusat Optik (px)", fontsize=8.5)
            axes[1].set_ylabel("Rata-rata Koreksi (px)", fontsize=8.5)
            axes[1].grid(True, linestyle="--", alpha=0.6)

        # Panel C: Horizontal bar chart of measured displacement percentiles + key optical metadata
        metric_labels = [
            "Pusat Optik",
            "Rata-Rata",
            "Median",
            "Persentil 90%",
            "Persentil 95%",
            "Sudut Tepi",
            "Maksimum",
        ]
        metric_vals = [
            stats["shift_center_px"],
            stats["shift_mean_px"],
            stats["shift_median_px"],
            stats["shift_p90_px"],
            stats["shift_p95_px"],
            stats["shift_corners_mean_px"],
            stats["shift_max_px"],
        ]
        bar_cols = ["#0ea5e9", "#0284c7", "#0369a1", "#f59e0b", "#ea580c", "#dc2626", "#b91c1c"]
        y_pos = np.arange(len(metric_labels))
        bars = axes[2].barh(y_pos, metric_vals, height=0.62, color=bar_cols, edgecolor="#0f172a", linewidth=0.5)
        axes[2].set_yticks(y_pos, metric_labels, fontsize=8.4)
        axes[2].invert_yaxis()
        axes[2].set_xlim(0, max(metric_vals + [5.0]) * 1.25)
        axes[2].set_xlabel("Besar Pergeseran Koreksi (piksel)", fontsize=8.5)
        axes[2].set_title("Statistik Pergeseran Piksel", fontsize=10.0, fontweight="bold")
        axes[2].grid(axis="x", linestyle="--", alpha=0.6)
        for bar, val in zip(bars, metric_vals):
            axes[2].text(
                val + max(metric_vals + [5.0]) * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.2f} px",
                va="center",
                ha="left",
                fontsize=8.0,
                fontweight="bold",
                color="#0f172a",
            )

        cd = rectifier.calib.dome_center_m
        remap_note = f"  |  Remap: {rect_ms_per_frame:.1f} ms/frame" if rect_ms_per_frame is not None else ""
        footer = (
            f"Input: {rectifier.calib.image_width}x{rectifier.calib.image_height} -> "
            f"Output Air-1: {rectifier.output_width}x{rectifier.output_height} (Valid {rectifier.valid_pixel_ratio*100:.1f}%)  |  "
            f"Desenter Cd: ({cd[0]*1000:.1f}, {cd[1]*1000:.1f}, {cd[2]*1000:.1f}) mm  |  "
            f"R_in={rectifier.calib.dome_radius_inner_m*1000:.0f} mm, t={rectifier.calib.dome_thickness_m*1000:.0f} mm  |  "
            f"FOV H: {stats['fov_air_deg'][0]:.1f}° -> {stats['fov_virtual_deg'][0]:.1f}°{remap_note}"
        )
        fig2.text(0.5, 0.02, footer, ha="center", va="bottom", fontsize=8.2, color="#334155")
        plt.subplots_adjust(left=0.03, right=0.98, top=0.84, bottom=0.14, wspace=0.26)
        fig2.savefig(analysis_path, dpi=220, facecolor="#ffffff")
        plt.close(fig2)
        out_info["analysis_png"] = str(analysis_path)

    return out_info


def _trace_coarse_virtual_uv(
    calib: DomePortCalibration,
    d_air: np.ndarray,
    *,
    z_plane_m: float,
    f_v: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace normalized air rays through dome into water plane and project to virtual pinhole."""
    p_exit, d_water, valid = trace_air_rays_through_dome(d_air, calib)
    denom = np.where(np.abs(d_water[..., 2]) > 1e-6, d_water[..., 2], 1e-6)
    t_w = (float(z_plane_m) - p_exit[..., 2]) / denom
    valid = valid & (t_w > 0.0) & (d_water[..., 2] > 0.05)
    x_w = p_exit[..., 0] + t_w * d_water[..., 0]
    y_w = p_exit[..., 1] + t_w * d_water[..., 1]
    u_p = float(f_v) * (x_w / float(z_plane_m)) + float(cx)
    v_p = float(f_v) * (y_w / float(z_plane_m)) + float(cy)
    return u_p, v_p, valid


def find_optimal_focal_scale(
    calib: DomePortCalibration,
    *,
    z_ref_m: float | None = None,
    crop_margin_pct: float = 5.0,
    scale_min: float = 0.80,
    scale_max: float = 1.35,
    num_steps: int = 23,
) -> dict[str, Any]:
    """Sweep virtual pinhole focal scale s to balance valid pixel retention and warp RMSE."""
    ref_z = float(calib.nominal_z_m if z_ref_m is None else z_ref_m)
    cw = 96
    ch = max(24, int(round(cw * calib.image_height / float(calib.image_width))))
    scale_to_full = float(calib.image_width) / float(cw)
    calib_c = calib.scaled_to(cw, ch)

    scales = np.linspace(float(scale_min), float(scale_max), max(5, int(num_steps)))
    rows: list[dict[str, float]] = []
    for s_val in scales:
        rect_c = DomeRectifier(
            calib_c,
            z_ref_m=ref_z,
            crop_margin_pct=crop_margin_pct,
            virtual_focal_scale=float(s_val),
            n_iter=15,
        )
        _, _, mag = rect_c.compute_displacement_fields()
        valid_mag = mag[rect_c.valid_mask]
        rmse_px = (
            float(np.sqrt(np.mean(valid_mag ** 2))) * scale_to_full
            if valid_mag.size
            else float("inf")
        )
        mean_px = float(np.mean(valid_mag)) * scale_to_full if valid_mag.size else float("inf")
        valid_pct = float(rect_c.valid_pixel_ratio * 100.0)
        rows.append(
            {
                "virtual_focal_scale": round(float(s_val), 4),
                "rmse_disp_px": round(rmse_px, 4) if math.isfinite(rmse_px) else 9999.0,
                "mean_disp_px": round(mean_px, 4) if math.isfinite(mean_px) else 9999.0,
                "valid_pixel_pct": round(valid_pct, 2),
            }
        )

    valid_candidates = [r for r in rows if r["valid_pixel_pct"] >= 90.0] or rows
    best_rmse_row = min(valid_candidates, key=lambda r: r["rmse_disp_px"])

    max_valid = max(r["valid_pixel_pct"] for r in rows)
    fov_thresh = max(98.5, max_valid - 0.5) if max_valid >= 98.5 else (max_valid - 0.5)
    high_fov_rows = [r for r in rows if r["valid_pixel_pct"] >= fov_thresh]
    best_balanced_row = min(high_fov_rows or rows, key=lambda r: r["rmse_disp_px"])

    return {
        "z_ref_m": ref_z,
        "crop_margin_pct": float(crop_margin_pct),
        "optimal_rmse_scale": float(best_rmse_row["virtual_focal_scale"]),
        "optimal_rmse_px": float(best_rmse_row["rmse_disp_px"]),
        "optimal_balanced_scale": float(best_balanced_row["virtual_focal_scale"]),
        "optimal_balanced_rmse_px": float(best_balanced_row["rmse_disp_px"]),
        "optimal_balanced_valid_pct": float(best_balanced_row["valid_pixel_pct"]),
        "curve": rows,
    }


def analyze_dome_sensitivity(
    calib: DomePortCalibration,
    *,
    z_ref_m: float | None = None,
    crop_margin_pct: float = 5.0,
) -> dict[str, Any]:
    """Compute physical optical sensitivity across focal scale s, Z_ref, decenter, thickness, and n_w."""
    ref_z = float(calib.nominal_z_m if z_ref_m is None else z_ref_m)
    scale_info = find_optimal_focal_scale(
        calib, z_ref_m=ref_z, crop_margin_pct=crop_margin_pct
    )

    # Coarse interior sensor ray grid for fast, exact Snell perturbation comparison
    gw, gh = 48, 36
    mx = calib.image_width * (float(crop_margin_pct) / 100.0)
    my = calib.image_height * (float(crop_margin_pct) / 100.0)
    us = np.linspace(mx, max(mx + 1.0, calib.image_width - 1.0 - mx), gw)
    vs = np.linspace(my, max(my + 1.0, calib.image_height - 1.0 - my), gh)
    grid_u, grid_v = np.meshgrid(us, vs)
    x_n, y_n = _raw_pixels_to_normalized_air(grid_u, grid_v, calib)
    d_air = np.stack([x_n, y_n, np.ones_like(x_n)], axis=-1)

    f_air = 0.5 * (float(calib.fx) + float(calib.fy))
    u_nom, v_nom, m_nom = _trace_coarse_virtual_uv(
        calib, d_air, z_plane_m=ref_z, f_v=f_air, cx=calib.cx, cy=calib.cy
    )

    def _rms_vs_nominal(u_p: np.ndarray, v_p: np.ndarray, m_p: np.ndarray) -> float | None:
        both = m_nom & m_p
        if not np.any(both):
            return None
        du = u_p[both] - u_nom[both]
        dv = v_p[both] - v_nom[both]
        return float(np.sqrt(np.mean(du * du + dv * dv)))

    def _safe_replace(**kwargs: Any) -> DomePortCalibration | None:
        try:
            return replace(calib, **kwargs)
        except ValueError:
            return None

    records: list[dict[str, Any]] = []
    for item in scale_info["curve"]:
        records.append(
            {
                "Kategori_Analisis": "Skala_Fokus_Virtual_s",
                "Nilai_Parameter": item["virtual_focal_scale"],
                "Satuan": "rasio_f_v/f_air",
                "Deviasi_Dari_Nominal": round(item["virtual_focal_scale"] - 1.0, 4),
                "RMSE_Error_px": item["rmse_disp_px"],
                "Piksel_Valid_pct": item["valid_pixel_pct"],
            }
        )

    # Z_ref parallax distance sensitivity: compares ray intersection at Z vs nominal Z_ref
    front_apex = calib.dome_center_m[2] + calib.dome_radius_outer_m
    z_candidates = sorted(
        {
            round(z, 3)
            for z in [0.35, 0.45, 0.55, 0.70, 0.85, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, ref_z]
            if z > front_apex + 0.03
        }
    )
    z_curve: list[dict[str, float]] = []
    for z_val in z_candidates:
        u_z, v_z, m_z = _trace_coarse_virtual_uv(
            calib, d_air, z_plane_m=z_val, f_v=f_air, cx=calib.cx, cy=calib.cy
        )
        rms_z = _rms_vs_nominal(u_z, v_z, m_z)
        if rms_z is None:
            continue
        z_curve.append({"z_m": z_val, "rms_px": round(rms_z, 4)})
        records.append(
            {
                "Kategori_Analisis": "Jarak_Ref_Z_m",
                "Nilai_Parameter": z_val,
                "Satuan": "meter",
                "Deviasi_Dari_Nominal": round(z_val - ref_z, 4),
                "RMSE_Error_px": round(rms_z, 4),
                "Piksel_Valid_pct": "",
            }
        )

    cd_x0, cd_y0, cd_z0 = calib.dome_center_m
    decenter_deltas_mm = [-15.0, -10.0, -6.0, -3.0, 0.0, 3.0, 6.0, 10.0, 15.0]
    cdx_curve: list[dict[str, float]] = []
    cdz_curve: list[dict[str, float]] = []
    for d_mm in decenter_deltas_mm:
        d_m = d_mm / 1000.0
        c_xy = _safe_replace(dome_center_m=(cd_x0 + d_m, cd_y0, cd_z0))
        if c_xy is not None:
            u_p, v_p, m_p = _trace_coarse_virtual_uv(
                c_xy, d_air, z_plane_m=ref_z, f_v=f_air, cx=calib.cx, cy=calib.cy
            )
            rms = _rms_vs_nominal(u_p, v_p, m_p)
            if rms is not None:
                cdx_curve.append({"delta_mm": d_mm, "rms_px": round(rms, 4)})
                records.append(
                    {
                        "Kategori_Analisis": "Desenter_Lateral_Cd_x",
                        "Nilai_Parameter": round((cd_x0 + d_m) * 1000.0, 2),
                        "Satuan": "mm",
                        "Deviasi_Dari_Nominal": d_mm,
                        "RMSE_Error_px": round(rms, 4),
                        "Piksel_Valid_pct": "",
                    }
                )

        c_z = _safe_replace(dome_center_m=(cd_x0, cd_y0, cd_z0 + d_m))
        if c_z is not None:
            u_p, v_p, m_p = _trace_coarse_virtual_uv(
                c_z, d_air, z_plane_m=ref_z, f_v=f_air, cx=calib.cx, cy=calib.cy
            )
            rms = _rms_vs_nominal(u_p, v_p, m_p)
            if rms is not None:
                cdz_curve.append({"delta_mm": d_mm, "rms_px": round(rms, 4)})
                records.append(
                    {
                        "Kategori_Analisis": "Desenter_Aksial_Cd_z",
                        "Nilai_Parameter": round((cd_z0 + d_m) * 1000.0, 2),
                        "Satuan": "mm",
                        "Deviasi_Dari_Nominal": d_mm,
                        "RMSE_Error_px": round(rms, 4),
                        "Piksel_Valid_pct": "",
                    }
                )

    t0_mm = calib.dome_thickness_m * 1000.0
    thick_curve: list[dict[str, float]] = []
    for dt_mm in [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]:
        t_new = (t0_mm + dt_mm) / 1000.0
        c_t = _safe_replace(dome_thickness_m=t_new) if t_new >= 0.0 else None
        if c_t is None:
            continue
        u_p, v_p, m_p = _trace_coarse_virtual_uv(
            c_t, d_air, z_plane_m=ref_z, f_v=f_air, cx=calib.cx, cy=calib.cy
        )
        rms = _rms_vs_nominal(u_p, v_p, m_p)
        if rms is not None:
            thick_curve.append({"delta_mm": dt_mm, "rms_px": round(rms, 4)})
            records.append(
                {
                    "Kategori_Analisis": "Tebal_Dome_tg",
                    "Nilai_Parameter": round(t0_mm + dt_mm, 2),
                    "Satuan": "mm",
                    "Deviasi_Dari_Nominal": dt_mm,
                    "RMSE_Error_px": round(rms, 4),
                    "Piksel_Valid_pct": "",
                }
            )

    nw_candidates = sorted({1.325, 1.330, 1.333, 1.337, 1.340, 1.345, round(calib.n_water, 4)})
    nw_curve: list[dict[str, float]] = []
    for nw_val in nw_candidates:
        c_nw = _safe_replace(n_water=nw_val)
        if c_nw is None:
            continue
        u_p, v_p, m_p = _trace_coarse_virtual_uv(
            c_nw, d_air, z_plane_m=ref_z, f_v=f_air, cx=calib.cx, cy=calib.cy
        )
        rms = _rms_vs_nominal(u_p, v_p, m_p)
        if rms is not None:
            nw_curve.append({"n_water": nw_val, "rms_px": round(rms, 4)})
            records.append(
                {
                    "Kategori_Analisis": "Indeks_Bias_Air_nw",
                    "Nilai_Parameter": nw_val,
                    "Satuan": "indeks",
                    "Deviasi_Dari_Nominal": round(nw_val - calib.n_water, 5),
                    "RMSE_Error_px": round(rms, 4),
                    "Piksel_Valid_pct": "",
                }
            )

    # Engineering tolerance ranking at realistic miscalibration offsets
    def _lookup_rms(curve_list: list[dict[str, float]], key: str, target: float) -> float:
        if not curve_list:
            return 0.0
        best = min(curve_list, key=lambda r: abs(r[key] - target))
        return float(best["rms_px"])

    tol_summary = [
        ("Desenter Lateral\n(+6 mm Cd_x)", _lookup_rms(cdx_curve, "delta_mm", 6.0)),
        ("Desenter Aksial\n(+6 mm Cd_z)", _lookup_rms(cdz_curve, "delta_mm", 6.0)),
        ("Jarak Dekat\n(Z=0.45 m vs Z_ref)", _lookup_rms(z_curve, "z_m", 0.45)),
        ("Tebal Kaca\n(+2 mm t_g)", _lookup_rms(thick_curve, "delta_mm", 2.0)),
        ("Air Laut vs Tawar\n(n_w=1.340)", _lookup_rms(nw_curve, "n_water", 1.340)),
    ]

    return {
        "scale_info": scale_info,
        "z_ref_m": ref_z,
        "n_water_nominal": float(calib.n_water),
        "cd_nominal_mm": [round(cd_x0 * 1000.0, 2), round(cd_y0 * 1000.0, 2), round(cd_z0 * 1000.0, 2)],
        "thickness_nominal_mm": round(t0_mm, 2),
        "z_curve": z_curve,
        "cdx_curve": cdx_curve,
        "cdz_curve": cdz_curve,
        "thickness_curve": thick_curve,
        "n_water_curve": nw_curve,
        "tolerance_ranking": [{"label": lbl, "rms_px": val} for lbl, val in tol_summary],
        "records": records,
    }


def save_sensitivity_and_scale_chart(
    sensitivity_data: dict[str, Any],
    *,
    out_png: str | Path,
    active_focal_scale: float = 1.0,
    run_title: str = "",
) -> str:
    """Plot optimal focal scale s* sweep and 4-parameter optical sensitivity curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9,
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.alpha": 0.4,
            "grid.linestyle": "--",
        }
    )

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    title_sfx = f" — {run_title}" if run_title else ""
    fig.suptitle(
        f"Sensitivitas Parameter Optik Dome & Skala Fokus Virtual s*{title_sfx}",
        fontsize=12.8,
        fontweight="bold",
        color="#0f172a",
        y=0.97,
    )

    # (0,0) Optimal Scale s* sweep (adapted from Lim et al. Fig. 2c)
    ax_s = axes[0, 0]
    sc_info = sensitivity_data["scale_info"]
    curve_s = sc_info["curve"]
    s_vals = [r["virtual_focal_scale"] for r in curve_s]
    s_rmse = [r["rmse_disp_px"] for r in curve_s]
    s_valid = [r["valid_pixel_pct"] for r in curve_s]

    l1 = ax_s.plot(
        s_vals, s_rmse, marker="o", markersize=3.8, linewidth=2.1, color="#0284c7", label="RMS Warp LUT (px)"
    )
    ax_s.set_ylabel("RMS Pergeseran Piksel (px)", color="#0284c7", fontweight="bold")
    ax_s.set_xlabel("Skala Fokus Virtual s = f_virtual / f_air")
    s_opt = sc_info["optimal_balanced_scale"]
    ax_s.set_title(f"Optimasi Skala Fokus Virtual (Aktif s={active_focal_scale:.2f}, s*={s_opt:.2f})", fontweight="bold")

    ax_v = ax_s.twinx()
    ax_v.grid(False)
    l2 = ax_v.plot(
        s_vals, s_valid, linestyle="-", marker="s", markersize=3.3, linewidth=1.8, color="#16a34a", label="Piksel Valid (%)"
    )
    ax_v.set_ylabel("Cakupan Piksel Valid (%)", color="#15803d", fontweight="bold")
    ax_v.set_ylim(min(min(s_valid) - 3.0, 82.0), 104.0)
    ax_s.set_ylim(0.0, max(s_rmse + [1.0]) * 1.25)

    l3 = [ax_s.axvline(active_focal_scale, linestyle="--", color="#334155", linewidth=1.4, label=f"Aktif s={active_focal_scale:.2f}")]
    l4 = [ax_s.axvline(s_opt, linestyle=":", color="#ea580c", linewidth=1.9, label=f"Optimal s*={s_opt:.2f}")]
    all_lines = l1 + l2 + l3 + l4
    ax_s.legend(all_lines, [ln.get_label() for ln in all_lines], loc="upper left", fontsize=7.6, ncol=2)

    # (0,1) Z_ref Parallax curve
    ax_z = axes[0, 1]
    z_pts = sensitivity_data["z_curve"]
    z_x = [r["z_m"] for r in z_pts]
    z_y = [r["rms_px"] for r in z_pts]
    z_nom = sensitivity_data["z_ref_m"]
    ax_z.plot(z_x, z_y, marker="o", linewidth=2.1, color="#0ea5e9", label="Deviasi Proyeksi vs Z_ref")
    ax_z.axvline(z_nom, linestyle="--", color="#16a34a", linewidth=1.5, label=f"Z_ref Kalibrasi ({z_nom:.2f} m)")
    ax_z.axvspan(min(z_x + [0.35]), min(0.65, max(z_x + [0.65])), color="#fef3c7", alpha=0.45, label="Zona Paralaks Dekat (<0.65 m)")
    ax_z.set_title("Pengaruh Jarak Objek Z terhadap Paralaks Dome", fontweight="bold")
    ax_z.set_xlabel("Jarak Objek di Air Z (meter)")
    ax_z.set_ylabel("Beda Proyeksi vs Z_ref (piksel RMS)")
    ax_z.set_ylim(0.0, max(z_y + [0.5]) * 1.22)
    ax_z.legend(loc="upper right", fontsize=8.0)

    # (1,0) Decenter Sensitivity V-Curves
    ax_cd = axes[1, 0]
    cdx_pts = sensitivity_data["cdx_curve"]
    cdz_pts = sensitivity_data["cdz_curve"]
    ax_cd.plot(
        [r["delta_mm"] for r in cdx_pts],
        [r["rms_px"] for r in cdx_pts],
        marker="o",
        linewidth=2.1,
        color="#e11d48",
        label="Desenter Lateral (ΔCd_x)",
    )
    ax_cd.plot(
        [r["delta_mm"] for r in cdz_pts],
        [r["rms_px"] for r in cdz_pts],
        marker="s",
        linewidth=2.1,
        color="#7c3aed",
        label="Desenter Aksial (ΔCd_z)",
    )
    ax_cd.axvline(0.0, linestyle="--", color="#64748b", linewidth=1.2)
    ax_cd.set_title("Sensitivitas Posisi Lensa dalam Dome (ΔCd)", fontweight="bold")
    ax_cd.set_xlabel("Pergeseran dari Posisi Kalibrasi ΔCd (mm)")
    ax_cd.set_ylabel("Error Reproyeksi Optik (piksel RMS)")
    all_cd_y = [r["rms_px"] for r in cdx_pts] + [r["rms_px"] for r in cdz_pts] + [0.5]
    ax_cd.set_ylim(0.0, max(all_cd_y) * 1.2)
    ax_cd.legend(loc="upper center", fontsize=8.2)

    # (1,1) Engineering Tolerance Ranking Bar Chart
    ax_rank = axes[1, 1]
    tol_items = sensitivity_data["tolerance_ranking"]
    r_labels = [it["label"] for it in tol_items][::-1]
    r_vals = [float(it["rms_px"]) for it in tol_items][::-1]
    y_pos = np.arange(len(r_labels))
    cols = ["#e11d48", "#7c3aed", "#0284c7", "#f59e0b", "#14b8a6"][::-1]
    bars = ax_rank.barh(y_pos, r_vals, height=0.58, color=cols[: len(r_vals)], edgecolor="#0f172a", linewidth=0.6)
    ax_rank.set_yticks(y_pos, r_labels, fontsize=8.2)
    ax_rank.set_xlim(0.0, max(r_vals + [1.0]) * 1.28)
    ax_rank.set_xlabel("Dampak Kesalahan Optik (piksel RMS)")
    ax_rank.set_title("Perbandingan Dampak Ketidakpastian Parameter", fontweight="bold")
    for bar, val in zip(bars, r_vals):
        ax_rank.annotate(
            f"{val:.2f} px",
            xy=(val, bar.get_y() + bar.get_height() / 2.0),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color="#0f172a",
        )

    cd_mm = sensitivity_data["cd_nominal_mm"]
    fig.subplots_adjust(left=0.07, right=0.94, top=0.89, bottom=0.11, hspace=0.36, wspace=0.31)
    fig.text(
        0.5,
        0.02,
        f"Nominal: Cd=({cd_mm[0]}, {cd_mm[1]}, {cd_mm[2]}) mm | Tebal={sensitivity_data['thickness_nominal_mm']} mm | "
        f"n_w={sensitivity_data['n_water_nominal']} | Z_ref={z_nom:.2f} m (Adaptasi metode analisis Lim et al., 2026 Sec. III-C & III-E)",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#475569",
    )
    fig.savefig(out_path, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    return str(out_path)


def calibrate_camera_air(
    images_dir: str | Path,
    *,
    cols: int,
    rows: int,
    square_mm: float,
    out_json: str | Path | None = None,
    dome_center_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dome_radius_inner_m: float = 0.051,
    dome_thickness_m: float = 0.004,
    n_water: float = 1.333,
) -> tuple[DomePortCalibration, dict[str, Any]]:
    """Run OpenCV checkerboard calibration on in-air images and emit a DomePortCalibration."""
    src = Path(images_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Calibration images directory not found: {src}")

    image_paths = sorted(
        p for p in src.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No calibration images found in {src}")

    pattern_size = (int(cols), int(rows))
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * (float(square_mm) / 1000.0)

    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    used_files: list[str] = []
    img_shape: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)

    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_shape is None:
            img_shape = (gray.shape[1], gray.shape[0])
        elif (gray.shape[1], gray.shape[0]) != img_shape:
            raise ValueError(
                f"Resolution mismatch in {path.name}: got {gray.shape[1]}x{gray.shape[0]}, "
                f"expected {img_shape[0]}x{img_shape[1]}"
            )

        found, corners = cv2.findChessboardCornersSB(gray, pattern_size, None)
        if not found:
            found, corners = cv2.findChessboardCorners(
                gray,
                pattern_size,
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
            )
            if found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        if found and corners is not None:
            objpoints.append(objp)
            imgpoints.append(corners.astype(np.float32))
            used_files.append(path.name)

    if len(objpoints) < 3 or img_shape is None:
        raise RuntimeError(
            f"Only detected checkerboard in {len(objpoints)}/{len(image_paths)} images "
            "(need at least 3 valid views)."
        )

    rms, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
    d_flat = dist.ravel().tolist()
    dist_4 = tuple(float(v) for v in (d_flat[:4] + [0.0] * 4)[:4])

    calib = DomePortCalibration(
        image_width=img_shape[0],
        image_height=img_shape[1],
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        camera_model="OPENCV",
        dist_coeffs=dist_4,
        dome_center_m=dome_center_m,
        dome_radius_inner_m=dome_radius_inner_m,
        dome_thickness_m=dome_thickness_m,
        n_air=1.000,
        n_glass=1.490,
        n_water=n_water,
        notes=(
            f"OpenCV in-air checkerboard calibration ({len(used_files)}/{len(image_paths)} views, "
            f"RMS={rms:.4f} px). Update dome_center_m from Calibmar underwater calibration."
        ),
    )
    if out_json is not None:
        calib.to_json(out_json)

    stats = {
        "total_images": len(image_paths),
        "detected_images": len(used_files),
        "used_files": used_files,
        "reprojection_rms_px": round(float(rms), 6),
        "image_size_wh": list(img_shape),
    }
    return calib, stats


def _collect_source_frames(
    input_path: Path,
    *,
    raw_dir: Path,
    fps: float,
    max_frames: int,
    image_ext: str,
) -> tuple[list[Path], dict[str, Any]]:
    """Collect or extract source frames evenly so CPU inference never chokes on huge videos."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    raw_dir.mkdir(parents=True, exist_ok=True)
    ext = image_ext.lower().lstrip(".")
    if ext not in ("png", "jpg", "jpeg"):
        raise ValueError(f"Unsupported frame image format: {image_ext}")

    if input_path.is_dir():
        all_imgs = sorted(
            p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not all_imgs:
            raise ValueError(f"No images found in directory: {input_path}")
        if max_frames > 0 and len(all_imgs) > max_frames:
            pick_idx = np.linspace(0, len(all_imgs) - 1, max_frames, dtype=int)
            selected = [all_imgs[int(i)] for i in pick_idx]
        else:
            selected = all_imgs

        saved_paths: list[Path] = []
        for out_i, src_p in enumerate(selected):
            img = cv2.imread(str(src_p))
            if img is None:
                raise ValueError(f"Cannot read image file: {src_p}")
            dst_p = raw_dir / f"{out_i:06d}.{ext}"
            cv2.imwrite(str(dst_p), img)
            saved_paths.append(dst_p)

        return saved_paths, {
            "source_type": "images",
            "total_available_frames": len(all_imgs),
            "selected_frames": len(saved_paths),
        }

    if input_path.is_file() and input_path.suffix.lower() in VIDEO_EXTENSIONS:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {input_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if not video_fps or not math.isfinite(video_fps) or video_fps <= 0 or video_fps > 240:
            video_fps = 30.0
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, int(round(video_fps / fps)))
        candidate_indices = list(range(0, max(total_video_frames, 1), stride))

        # Decimate evenly up front if sampled frames exceed max_frames to save disk & time.
        if max_frames > 0 and total_video_frames > 0 and len(candidate_indices) > max_frames:
            pick = np.linspace(0, len(candidate_indices) - 1, max_frames, dtype=int)
            candidate_indices = [candidate_indices[int(i)] for i in pick]
        target_set = set(candidate_indices) if total_video_frames > 0 else None

        saved_paths = []
        idx = 0
        out_i = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            take = (idx in target_set) if target_set is not None else (idx % stride == 0)
            if take:
                dst_p = raw_dir / f"{out_i:06d}.{ext}"
                cv2.imwrite(str(dst_p), frame)
                saved_paths.append(dst_p)
                out_i += 1
                if target_set is None and max_frames > 0 and out_i >= max_frames:
                    break
            idx += 1
        cap.release()

        if not saved_paths:
            raise RuntimeError(f"No frames extracted from video: {input_path}")

        return saved_paths, {
            "source_type": "video",
            "video_fps": round(float(video_fps), 3),
            "requested_fps": float(fps),
            "frame_stride": stride,
            "total_video_frames": idx,
            "selected_frames": len(saved_paths),
        }

    raise ValueError(f"Input must be a video file or image directory, got: {input_path}")


def detect_pose_outliers(extrinsics_w2c: np.ndarray) -> list[int]:
    """Identify isolated teleported / 180-deg flipped camera frames from sequential poses."""
    n = int(len(extrinsics_w2c))
    if n < 5:
        return []

    centers = np.zeros((n, 3), dtype=np.float64)
    forwards = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        ext = np.asarray(extrinsics_w2c[i], dtype=np.float64)
        h4 = np.eye(4, dtype=np.float64)
        h4[: ext.shape[0], :4] = ext
        c2w = np.linalg.inv(h4)
        centers[i] = c2w[:3, 3]
        fwd = c2w[:3, 2]
        fwd_norm = float(np.linalg.norm(fwd))
        forwards[i] = fwd / max(fwd_norm, 1e-8)

    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    med_step = max(float(np.median(steps)), 1e-4)
    med_center = np.median(centers, axis=0)
    scene_r = max(float(np.median(np.linalg.norm(centers - med_center, axis=1))), med_step, 1e-4)

    scored_outliers: list[tuple[int, float]] = []

    def _eval_bracket(idx: int, prev_i: int, next_i: int) -> None:
        d_prev = float(np.linalg.norm(centers[idx] - centers[prev_i]))
        d_next = float(np.linalg.norm(centers[idx] - centers[next_i]))
        mid = 0.5 * (centers[prev_i] + centers[next_i])
        d_mid = float(np.linalg.norm(centers[idx] - mid))
        f_avg = forwards[prev_i] + forwards[next_i]
        f_norm = float(np.linalg.norm(f_avg))
        fwd_cos = float(np.dot(forwards[idx], f_avg / f_norm)) if f_norm > 1e-6 else 1.0
        neighbor_f_diff = float(np.linalg.norm(forwards[prev_i] - forwards[next_i]))

        pos_jump = d_mid > max(3.0 * med_step, 0.42 * scene_r) and min(d_prev, d_next) > max(
            2.4 * med_step, 0.32 * scene_r
        )
        flip_jump = (
            fwd_cos < -0.15
            and neighbor_f_diff < 0.85
            and d_mid > max(1.8 * med_step, 0.25 * scene_r)
        )
        if pos_jump or flip_jump:
            scored_outliers.append((idx, d_mid))

    for i in range(n):
        if 1 <= i <= n - 2:
            _eval_bracket(i, i - 1, i + 1)
        elif i == 0:
            if float(np.linalg.norm(centers[-1] - centers[1])) < 2.8 * med_step:
                _eval_bracket(0, n - 1, 1)
            else:
                d_01 = float(np.linalg.norm(centers[0] - centers[1]))
                d_02 = float(np.linalg.norm(centers[0] - centers[2]))
                d_12 = max(float(np.linalg.norm(centers[1] - centers[2])), 1e-4)
                fwd_cos0 = float(np.dot(forwards[0], forwards[1]))
                if d_01 > max(3.5 * med_step, 0.50 * scene_r) and (
                    d_02 > 2.2 * d_12 or fwd_cos0 < 0.0
                ):
                    scored_outliers.append((0, d_01))
        else:
            if float(np.linalg.norm(centers[0] - centers[n - 2])) < 2.8 * med_step:
                _eval_bracket(n - 1, n - 2, 0)
            else:
                d_last = float(np.linalg.norm(centers[-1] - centers[-2]))
                d_last2 = float(np.linalg.norm(centers[-1] - centers[-3]))
                d_prev2 = max(float(np.linalg.norm(centers[-2] - centers[-3])), 1e-4)
                fwd_cos_last = float(np.dot(forwards[-1], forwards[-2]))
                if d_last > max(3.5 * med_step, 0.50 * scene_r) and (
                    d_last2 > 2.2 * d_prev2 or fwd_cos_last < 0.0
                ):
                    scored_outliers.append((n - 1, d_last))

    if not scored_outliers:
        return []

    max_drop = min(len(scored_outliers), n // 4, n - 4)
    if max_drop <= 0:
        return []

    scored_outliers.sort(key=lambda item: item[1], reverse=True)
    return sorted(idx for idx, _ in scored_outliers[:max_drop])


def _filter_prediction_by_indices(prediction: Any, keep_indices: list[int]) -> Any:
    """Slice all per-view arrays on a DA3 Prediction object to `keep_indices`."""
    extrinsics = getattr(prediction, "extrinsics", None)
    if extrinsics is None:
        return prediction
    n_orig = int(len(extrinsics))
    if len(keep_indices) == n_orig:
        return prediction

    idx_arr = np.asarray(keep_indices, dtype=np.int64)
    for attr in ("depth", "conf", "extrinsics", "intrinsics", "processed_images", "sky", "sky_mask"):
        val = getattr(prediction, attr, None)
        if isinstance(val, np.ndarray) and val.ndim >= 1 and val.shape[0] == n_orig:
            setattr(prediction, attr, val[idx_arr])
    return prediction


def _resolve_num_max_points(num_frames: int, num_max_points: int | None) -> int:
    """Scale point cloud cap smoothly with view count when caller leaves automatic budget."""
    if num_max_points is not None and int(num_max_points) > 0:
        return int(num_max_points)
    return min(2_500_000, max(1_000_000, int(num_frames) * 60_000))


def _run_da3_inference_on_paths(
    model: DepthAnything3,
    frame_paths: Sequence[Path],
    *,
    export_dir: Path,
    process_res: int,
    process_res_method: str,
    ref_view_strategy: str,
    conf_thresh_percentile: float,
    num_max_points: int,
    show_cameras: bool,
    filter_pose_outliers: bool = True,
    auto_level_floor: bool = True,
    export_format: str = "glb",
) -> dict[str, Any]:
    """Run DA3 inference, optionally filter pose outliers and level floor, and export assets."""
    export_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with torch.no_grad():
        prediction = model.inference(
            [str(p) for p in frame_paths],
            export_dir=None,
            export_format="",
            process_res=int(process_res),
            process_res_method=process_res_method,
            ref_view_strategy=ref_view_strategy,
            conf_thresh_percentile=conf_thresh_percentile,
            num_max_points=int(num_max_points),
            show_cameras=show_cameras,
        )

    n_total = len(frame_paths)
    outlier_indices: list[int] = []
    kept_indices = list(range(n_total))
    if filter_pose_outliers and getattr(prediction, "extrinsics", None) is not None:
        outlier_indices = detect_pose_outliers(prediction.extrinsics)
        if outlier_indices:
            outlier_set = set(outlier_indices)
            kept_indices = [i for i in range(n_total) if i not in outlier_set]
            prediction = _filter_prediction_by_indices(prediction, kept_indices)
            logger.info(
                f"Filtered {len(outlier_indices)} pose outlier frame(s) {outlier_indices} before GLB export."
            )

    if "glb" in export_format:
        export_to_glb(
            prediction,
            str(export_dir),
            num_max_points=int(num_max_points),
            conf_thresh_percentile=conf_thresh_percentile,
            show_cameras=show_cameras,
            auto_level_floor=auto_level_floor,
        )

    # Save mini_npz synchronously (upstream export_to_mini_npz uses a fire-and-forget thread).
    if getattr(prediction, "depth", None) is not None:
        npz_path = export_dir / "exports" / "mini_npz" / "results.npz"
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        save_dict: dict[str, Any] = {"depth": np.round(prediction.depth, 8)}
        if getattr(prediction, "conf", None) is not None:
            save_dict["conf"] = np.round(prediction.conf, 2)
        if getattr(prediction, "extrinsics", None) is not None:
            save_dict["extrinsics"] = prediction.extrinsics
        if getattr(prediction, "intrinsics", None) is not None:
            save_dict["intrinsics"] = prediction.intrinsics
        np.savez_compressed(npz_path, **save_dict)

    infer_s = time.perf_counter() - t0

    pred_intr_mean = (
        np.mean(prediction.intrinsics, axis=0).tolist()
        if getattr(prediction, "intrinsics", None) is not None
        else None
    )
    depth_shape = list(prediction.depth.shape) if getattr(prediction, "depth", None) is not None else None
    mean_conf = (
        round(float(np.mean(prediction.conf)), 4)
        if getattr(prediction, "conf", None) is not None
        else None
    )
    glb_path = export_dir / "scene.glb"
    return {
        "export_dir": str(export_dir),
        "scene_glb": str(glb_path) if glb_path.is_file() else None,
        "glb_size_bytes": int(glb_path.stat().st_size) if glb_path.is_file() else 0,
        "process_res": int(process_res),
        "process_res_method": process_res_method,
        "ref_view_strategy": ref_view_strategy,
        "num_frames": len(kept_indices),
        "num_input_frames": n_total,
        "kept_frame_indices": kept_indices,
        "dropped_outlier_indices": outlier_indices,
        "depth_tensor_shape": depth_shape,
        "mean_conf": mean_conf,
        "da3_pred_intrinsics_mean": pred_intr_mean,
        "inference_and_export_s": round(infer_s, 3),
    }


def run_dome_reconstruction(
    input_path: str | Path,
    calib_path: str | Path,
    *,
    export_root: str | Path = "workspace/dome_runs",
    run_name: str | None = None,
    model_dir: str = "depth-anything/DA3-SMALL",
    device: str = "auto",
    process_res: int = 336,
    process_res_method: str = "upper_bound_resize",
    ref_view_strategy: str = "saddle_balanced",
    fps: float = 1.0,
    max_frames: int = 25,
    z_ref_m: float | None = None,
    crop_margin_pct: float = 5.0,
    virtual_focal_scale: float = 1.0,
    auto_focal_scale: bool = False,
    radius_type: str = "inner",
    image_format: str = "png",
    conf_thresh_percentile: float = 42.0,
    num_max_points: int | None = None,
    show_cameras: bool = True,
    filter_pose_outliers: bool = True,
    auto_level_floor: bool = True,
    compare_raw: bool = False,
    rectify_only: bool = False,
    model: DepthAnything3 | None = None,
) -> dict[str, Any]:
    """End-to-end dome-port correction + DA3-SMALL 3D reconstruction + benchmark logging."""
    t_total_start = time.perf_counter()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = run_name.strip() if run_name else f"{Path(input_path).stem}_{stamp}"
    run_dir = Path(export_root) / label
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = run_dir / "raw_frames"
    t_extract = time.perf_counter()
    raw_paths, source_info = _collect_source_frames(
        Path(input_path),
        raw_dir=raw_dir,
        fps=fps,
        max_frames=max_frames,
        image_ext=image_format,
    )
    extract_s = time.perf_counter() - t_extract

    first_img = cv2.imread(str(raw_paths[0]))
    if first_img is None:
        raise RuntimeError(f"Failed to read extracted frame: {raw_paths[0]}")
    h_in, w_in = first_img.shape[:2]

    calib = load_calibration(calib_path, radius_type=radius_type, nominal_z_m=z_ref_m).scaled_to(
        w_in, h_in
    )
    resolved_focal_scale = float(virtual_focal_scale)
    opt_scale_info: dict[str, Any] | None = None
    if auto_focal_scale:
        opt_scale_info = find_optimal_focal_scale(
            calib, z_ref_m=z_ref_m, crop_margin_pct=crop_margin_pct
        )
        resolved_focal_scale = float(opt_scale_info["optimal_balanced_scale"])

    rectifier = DomeRectifier(
        calib,
        z_ref_m=z_ref_m,
        crop_margin_pct=crop_margin_pct,
        virtual_focal_scale=resolved_focal_scale,
    )

    air1_dir = run_dir / "air1_rectified"
    rectified_dir = air1_dir / "rectified_frames"
    previews_dir = air1_dir / "previews"
    rectified_dir.mkdir(parents=True, exist_ok=True)

    t_rect = time.perf_counter()
    rectified_paths: list[Path] = []
    preview_step = max(1, len(raw_paths) // 4)
    for idx, raw_p in enumerate(raw_paths):
        raw_bgr = cv2.imread(str(raw_p))
        if raw_bgr is None:
            raise RuntimeError(f"Failed to read frame: {raw_p}")
        if raw_bgr.shape[:2] != (h_in, w_in):
            raw_bgr = cv2.resize(raw_bgr, (w_in, h_in), interpolation=cv2.INTER_AREA)
        rect_bgr = rectifier.rectify(raw_bgr)
        out_p = rectified_dir / raw_p.name
        cv2.imwrite(str(out_p), rect_bgr)
        rectified_paths.append(out_p)
        if idx % preview_step == 0:
            save_comparison_preview(
                raw_bgr, rect_bgr, previews_dir / f"compare_{idx:04d}.jpg"
            )
    rectify_s = time.perf_counter() - t_rect

    calib.to_json(air1_dir / "calibration_used.json")
    rect_meta = rectifier.metadata_dict()
    if opt_scale_info is not None:
        rect_meta["auto_focal_scale"] = True
        rect_meta["optimal_scale_summary"] = {
            "optimal_balanced_scale": opt_scale_info["optimal_balanced_scale"],
            "optimal_rmse_scale": opt_scale_info["optimal_rmse_scale"],
        }
    remap_ms_per_frame = round((rectify_s / max(len(raw_paths), 1)) * 1000.0, 2)
    lut_vis = save_lut_warp_visualization(
        rectifier,
        heatmap_png=previews_dir / "lut_warp_heatmap.png",
        raw_bgr=first_img,
        rect_ms_per_frame=remap_ms_per_frame,
        run_title=label,
    )
    rect_meta["lut_warp_heatmap"] = lut_vis["heatmap_png"]
    (air1_dir / "rectification_metadata.json").write_text(
        json.dumps(rect_meta, indent=2), encoding="utf-8"
    )

    report: dict[str, Any] = {
        "run_name": label,
        "run_dir": str(run_dir.resolve()),
        "input_path": str(Path(input_path).resolve()),
        "calib_path": str(Path(calib_path).resolve()),
        "source_info": source_info,
        "rectification": {
            **rect_meta,
            "extract_s": round(extract_s, 3),
            "rectify_frames_s": round(rectify_s, 3),
            "rectify_ms_per_frame": remap_ms_per_frame,
        },
        "air1_rectified": None,
        "air0_raw": None,
    }

    if not rectify_only:
        resolved_device = resolve_device(device)
        t_load = time.perf_counter()
        active_model = model
        if active_model is None:
            active_model = DepthAnything3.from_pretrained(model_dir).to(resolved_device)
            active_model.eval()
        load_s = time.perf_counter() - t_load

        report["model_dir"] = model_dir
        report["device"] = resolved_device
        report["model_load_s"] = round(load_s, 3)

        resolved_max_points = _resolve_num_max_points(len(raw_paths), num_max_points)

        report["air1_rectified"] = _run_da3_inference_on_paths(
            active_model,
            rectified_paths,
            export_dir=air1_dir,
            process_res=process_res,
            process_res_method=process_res_method,
            ref_view_strategy=ref_view_strategy,
            conf_thresh_percentile=conf_thresh_percentile,
            num_max_points=resolved_max_points,
            show_cameras=show_cameras,
            filter_pose_outliers=filter_pose_outliers,
            auto_level_floor=auto_level_floor,
        )

        if compare_raw:
            air0_dir = run_dir / "air0_raw"
            report["air0_raw"] = _run_da3_inference_on_paths(
                active_model,
                raw_paths,
                export_dir=air0_dir,
                process_res=process_res,
                process_res_method=process_res_method,
                ref_view_strategy=ref_view_strategy,
                conf_thresh_percentile=conf_thresh_percentile,
                num_max_points=resolved_max_points,
                show_cameras=show_cameras,
                filter_pose_outliers=filter_pose_outliers,
                auto_level_floor=auto_level_floor,
            )

    report["total_s"] = round(time.perf_counter() - t_total_start, 3)
    report_path = run_dir / "run_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not rectify_only:
        from depth_anything_3.services.dome_metrics import export_run_evaluation_csvs

        csv_res = export_run_evaluation_csvs(run_dir)
        report["csv_reports"] = csv_res["files"]
        report["chart_reports"] = csv_res["charts"]
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["report_path"] = str(report_path)
    return report

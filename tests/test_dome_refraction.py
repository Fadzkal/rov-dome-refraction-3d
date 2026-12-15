"""Automated verification tests for dome-port refraction correction and DA3-SMALL pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

# Ensure editable/source package import works directly from workspace root.
SRC_ROOT = Path(__file__).resolve().parent.parent / "Depth-Anything-3" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from depth_anything_3.services.dome_metrics import (
    compute_planarity_curvature_kappa,
    evaluate_2d_straightness_batch,
    export_run_evaluation_csvs,
    measure_checkerboard_straightness_px,
)
from depth_anything_3.services.dome_refraction import (
    DomePortCalibration,
    DomeRectifier,
    analyze_dome_sensitivity,
    calibrate_camera_air,
    detect_pose_outliers,
    find_optimal_focal_scale,
    load_calibration,
    render_synthetic_dome_image,
    run_dome_reconstruction,
    save_sensitivity_and_scale_chart,
    snell_refract,
    trace_air_rays_through_dome,
)
from depth_anything_3.services.explorer import EXPLORER_HTML, discover_scans
from depth_anything_3.specs import Prediction
from depth_anything_3.utils.export.glb import export_to_glb


def _build_grid_target(size_px: int = 1200) -> np.ndarray:
    """Create a bright target texture with saturated green horizontal border lines."""
    img = np.full((size_px, size_px, 3), 245, dtype=np.uint8)
    step = size_px // 12
    for r in range(0, size_px, step):
        for c in range(0, size_px, step):
            if ((r // step) + (c // step)) % 2 == 0:
                cv2.rectangle(img, (c, r), (c + step, r + step), (195, 205, 215), -1)
    margin = int(round(size_px * 0.20))
    cv2.line(img, (margin, margin), (size_px - margin, margin), (0, 210, 0), 8)
    cv2.line(img, (margin, size_px - margin), (size_px - margin, size_px - margin), (0, 210, 0), 8)
    cv2.rectangle(
        img,
        (size_px // 3, size_px // 3),
        (2 * size_px // 3, 2 * size_px // 3),
        (220, 80, 20),
        8,
    )
    return img


def _measure_green_line_curvature_px(img_bgr: np.ndarray) -> float:
    """Measure max RMS residual (px) of upper and lower green horizontal lines from straight fits."""
    b, g, r = cv2.split(img_bgr)
    mask = (g > 150) & (r < 90) & (b < 90)
    ys, xs = np.where(mask)
    if len(xs) < 20:
        raise AssertionError("Green test lines not found in image.")
    half_h = img_bgr.shape[0] // 2
    curvatures: list[float] = []
    for half_mask in (ys < half_h, ys >= half_h):
        xh = xs[half_mask]
        yh = ys[half_mask]
        if len(xh) < 20:
            continue
        uniq_x = np.unique(xh)
        mean_y = np.array([np.mean(yh[xh == ux]) for ux in uniq_x])
        slope, intercept = np.polyfit(uniq_x, mean_y, 1)
        fit_y = slope * uniq_x + intercept
        rms = float(np.sqrt(np.mean((mean_y - fit_y) ** 2)))
        curvatures.append(rms)
    return max(curvatures)


def _draw_synthetic_checkerboard_views(
    out_dir: Path, cols: int = 7, rows: int = 5, square_px: int = 36
) -> tuple[DomePortCalibration, list[Path]]:
    """Render synthetic perspective checkerboard images with known intrinsics and distortion."""
    w, h = 640, 480
    fx, fy, cx, cy = 460.0, 460.0, 320.0, 240.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.15, 0.04, 0.001, -0.001, 0.0], dtype=np.float64)

    board_w, board_h = (cols + 1) * square_px, (rows + 1) * square_px
    board = np.full((board_h, board_w, 3), 240, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x0, y0 = c * square_px, r * square_px
                board[y0 : y0 + square_px, x0 : x0 + square_px] = (20, 20, 20)

    obj_corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [board_w - 1, 0.0, 0.0],
            [board_w - 1, board_h - 1, 0.0],
            [0.0, board_h - 1, 0.0],
        ],
        dtype=np.float32,
    )
    # 3D target scale: 0.025m per square
    sq_m = 0.025
    phys_corners = np.array(
        [
            [-0.5 * (cols + 1) * sq_m, -0.5 * (rows + 1) * sq_m, 0.0],
            [0.5 * (cols + 1) * sq_m, -0.5 * (rows + 1) * sq_m, 0.0],
            [0.5 * (cols + 1) * sq_m, 0.5 * (rows + 1) * sq_m, 0.0],
            [-0.5 * (cols + 1) * sq_m, 0.5 * (rows + 1) * sq_m, 0.0],
        ],
        dtype=np.float32,
    )

    poses = [
        (np.array([0.05, 0.10, 0.02]), np.array([0.0, 0.0, 0.42])),
        (np.array([-0.18, 0.15, 0.08]), np.array([-0.03, 0.02, 0.46])),
        (np.array([0.22, -0.18, -0.05]), np.array([0.04, -0.02, 0.48])),
        (np.array([-0.10, -0.22, 0.14]), np.array([0.01, 0.03, 0.50])),
        (np.array([0.15, 0.05, -0.18]), np.array([-0.02, -0.03, 0.44])),
        (np.array([0.0, 0.25, 0.05]), np.array([0.0, 0.01, 0.40])),
    ]
    # Inverse distortion lookup for rendering realistic camera distortion cleanly:
    u_g, v_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    undist_pts = cv2.undistortPoints(
        np.stack([u_g, v_g], axis=-1).reshape(-1, 1, 2), K, dist, P=K
    ).reshape(h, w, 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for i, (rvec, tvec) in enumerate(poses):
        proj, _ = cv2.projectPoints(phys_corners, rvec, tvec, K, None)
        dst_quad = np.ascontiguousarray(proj.reshape(4, 2), dtype=np.float32)
        src_quad = np.ascontiguousarray(obj_corners[:, :2], dtype=np.float32)
        H_mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
        ideal_view = cv2.warpPerspective(board, H_mat, (w, h), borderValue=(245, 245, 245))
        distorted = cv2.remap(
            ideal_view,
            undist_pts[..., 0].astype(np.float32),
            undist_pts[..., 1].astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderValue=(245, 245, 245),
        )
        p = out_dir / f"calib_{i:02d}.png"
        cv2.imwrite(str(p), distorted)
        saved.append(p)

    truth = DomePortCalibration(
        image_width=w,
        image_height=h,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        dist_coeffs=tuple(float(x) for x in dist[:4]),
    )
    return truth, saved


class DomeRefractionUnitTests(unittest.TestCase):
    """Physics, parser, rectification, and pipeline integration tests."""

    def test_snell_physics_and_centered_dome_invariance(self) -> None:
        # Normal incidence must keep direction identical.
        n = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
        d, valid = snell_refract(n, n, 1.0, 1.49)
        self.assertTrue(bool(valid[0]))
        np.testing.assert_allclose(d, n, atol=1e-7)

        # Oblique incidence must satisfy Snell's invariant n1*sin(theta1) == n2*sin(theta2).
        angle_in = math.radians(28.0)
        d_in = np.array([[math.sin(angle_in), 0.0, math.cos(angle_in)]], dtype=np.float64)
        d_out, valid_ob = snell_refract(d_in, n, 1.0, 1.333)
        self.assertTrue(bool(valid_ob[0]))
        sin1 = abs(d_in[0, 0])
        sin2 = abs(d_out[0, 0])
        self.assertAlmostEqual(1.0 * sin1, 1.333 * sin2, places=6)

        # Concentric perfectly centered dome (C_d = 0) introduces zero angular bend.
        centered = DomePortCalibration(
            image_width=640,
            image_height=480,
            fx=420.0,
            fy=420.0,
            cx=320.0,
            cy=240.0,
            dome_center_m=(0.0, 0.0, 0.0),
            dome_radius_inner_m=0.051,
            dome_thickness_m=0.004,
        )
        rays = np.array([[0.3, -0.2, 1.0], [-0.4, 0.35, 1.0]], dtype=np.float64)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        _, d_water, v_mask = trace_air_rays_through_dome(rays, centered)
        self.assertTrue(bool(np.all(v_mask)))
        np.testing.assert_allclose(d_water, rays, atol=1e-7)

    def test_calibration_parsers_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Test Calibmar cameras.txt parsing (OPENCV + 8 dome params).
            cam_txt = tmp_path / "cameras.txt"
            cam_txt.write_text(
                "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                "1 OPENCV 640 480 420.5 421.0 319.5 238.5 -0.18 0.05 0.001 -0.002 "
                "0.008 -0.004 0.016 0.051 0.004 1.0 1.49 1.333\n",
                encoding="utf-8",
            )
            cal = load_calibration(cam_txt)
            self.assertEqual(cal.image_width, 640)
            self.assertAlmostEqual(cal.fx, 420.5)
            self.assertAlmostEqual(cal.dome_radius_outer_m, 0.055, places=6)
            self.assertEqual(cal.dome_center_m, (0.008, -0.004, 0.016))

            # Test JSON round-trip using outer radius specification.
            json_path = tmp_path / "outer.json"
            json_path.write_text(
                json.dumps(
                    {
                        "image_width": 640,
                        "image_height": 480,
                        "fx": 420.0,
                        "fy": 420.0,
                        "cx": 320.0,
                        "cy": 240.0,
                        "dome_center_m": [0.005, 0.0, 0.015],
                        "dome_radius_outer_m": 0.055,
                        "dome_thickness_m": 0.004,
                    }
                ),
                encoding="utf-8",
            )
            cal2 = load_calibration(json_path)
            self.assertAlmostEqual(cal2.dome_radius_inner_m, 0.051, places=6)

            with self.assertRaises(ValueError):
                DomePortCalibration(
                    image_width=640,
                    image_height=480,
                    fx=420.0,
                    fy=420.0,
                    cx=320.0,
                    cy=240.0,
                    dome_center_m=(0.0, 0.0, 0.06),
                    dome_radius_inner_m=0.051,
                )

    def test_rectifier_unwarps_combined_lens_and_decentered_dome_distortion(self) -> None:
        texture = _build_grid_target(1200)
        cases = [
            ("forward_decenter", (0.009, -0.006, 0.022), (-0.18, 0.04, 0.002, -0.001), 1.0),
            ("backward_decenter", (-0.008, 0.005, -0.020), (0.18, 0.04, 0.001, 0.001), 1.15),
        ]
        for label, dome_center, dist_coeffs, focal_scale in cases:
            with self.subTest(case=label):
                calib = DomePortCalibration(
                    image_width=640,
                    image_height=480,
                    fx=420.0,
                    fy=420.0,
                    cx=320.0,
                    cy=240.0,
                    camera_model="OPENCV",
                    dist_coeffs=dist_coeffs,
                    dome_center_m=dome_center,
                    dome_radius_inner_m=0.051,
                    dome_thickness_m=0.004,
                    n_air=1.000,
                    n_glass=1.490,
                    n_water=1.333,
                    nominal_z_m=1.0,
                )
                raw_dome = render_synthetic_dome_image(
                    texture, texture_phys_width_m=1.45, calib=calib, z_plane_m=1.0
                )
                rectifier = DomeRectifier(
                    calib, z_ref_m=1.0, crop_margin_pct=5.0, virtual_focal_scale=focal_scale
                )
                rectified = rectifier.rectify(raw_dome)

                self.assertLess(rectifier.lut_residual_p995_px, 1e-3)
                self.assertEqual(
                    (rectified.shape[1], rectified.shape[0]),
                    (rectifier.output_width, rectifier.output_height),
                )
                self.assertGreater(rectifier.valid_pixel_ratio, 0.90)

                curv_raw = _measure_green_line_curvature_px(raw_dome)
                curv_rect = _measure_green_line_curvature_px(rectified)
                self.assertGreater(curv_raw, 1.5)
                self.assertLess(curv_rect, 0.65)
                self.assertLess(curv_rect, curv_raw * 0.25)

    def test_air_checkerboard_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            truth, _ = _draw_synthetic_checkerboard_views(tmp_path / "air")
            out_json = tmp_path / "calibrated.json"
            est, stats = calibrate_camera_air(
                tmp_path / "air", cols=7, rows=5, square_mm=25.0, out_json=out_json
            )
            self.assertTrue(out_json.is_file())
            self.assertEqual(stats["detected_images"], 6)
            self.assertLess(stats["reprojection_rms_px"], 1.5)
            self.assertAlmostEqual(est.fx, truth.fx, delta=15.0)
            self.assertAlmostEqual(est.fy, truth.fy, delta=15.0)


class EndToEndPipelineIntegrationTest(unittest.TestCase):
    """Verify full DA3-SMALL 3D export + Explorer discovery with minimal 2-frame synthetic run."""

    def test_run_dome_reconstruction_exports_glb_and_explorer_finds_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            calib = DomePortCalibration(
                image_width=320,
                image_height=240,
                fx=210.0,
                fy=210.0,
                cx=160.0,
                cy=120.0,
                camera_model="OPENCV",
                dist_coeffs=(-0.15, 0.04, 0.0, 0.0),
                dome_center_m=(0.006, -0.004, 0.015),
                dome_radius_inner_m=0.051,
                dome_thickness_m=0.004,
                nominal_z_m=1.0,
            )
            calib_file = calib.to_json(tmp_path / "calib.json")

            texture = _build_grid_target(800)
            frames_dir = tmp_path / "frames"
            frames_dir.mkdir()
            for idx, shift_z in enumerate((0.95, 1.05)):
                raw = render_synthetic_dome_image(
                    texture, texture_phys_width_m=1.5, calib=calib, z_plane_m=shift_z
                )
                cv2.imwrite(str(frames_dir / f"frame_{idx:03d}.png"), raw)

            export_root = tmp_path / "workspace" / "dome_runs"
            report = run_dome_reconstruction(
                input_path=frames_dir,
                calib_path=calib_file,
                export_root=export_root,
                run_name="unit_smoke",
                device="cpu",
                process_res=224,
                max_frames=2,
                compare_raw=True,
            )
            self.assertTrue(Path(report["report_path"]).is_file())
            self.assertTrue(Path(report["air1_rectified"]["scene_glb"]).is_file())
            self.assertTrue(Path(report["air0_raw"]["scene_glb"]).is_file())
            self.assertTrue((Path(report["air1_rectified"]["export_dir"]) / "exports" / "mini_npz" / "results.npz").is_file())
            self.assertIn("csv_reports", report)
            self.assertIn("lut_stats", report["csv_reports"])
            for csv_file in report["csv_reports"].values():
                self.assertTrue(Path(csv_file).is_file())
            self.assertIn("chart_reports", report)
            self.assertIn("conclusion_chart", report["chart_reports"])
            self.assertIn("lut_chart", report["chart_reports"])
            self.assertIn("lut_heatmap", report["chart_reports"])
            for chart_file in report["chart_reports"].values():
                self.assertTrue(Path(chart_file).is_file())
            self.assertGreater(report["rectification"]["warp_stats"]["shift_max_px"], 1.0)

            _, scans = discover_scans(tmp_path / "workspace")
            scan_ids = {s["id"] for s in scans}
            self.assertIn("dome_runs/unit_smoke/air1_rectified", scan_ids)
            self.assertIn("dome_runs/unit_smoke/air0_raw", scan_ids)
            self.assertIn("btn-elev", EXPLORER_HTML)
            self.assertIn("jetBathymetry", EXPLORER_HTML)
            self.assertIn("uColorMode", EXPLORER_HTML)

    def test_2d_checkerboard_straightness_eval_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            truth, raw_paths = _draw_synthetic_checkerboard_views(tmp_path / "raw")
            rect_dir = tmp_path / "rect"
            rect_dir.mkdir()
            # Build undistortion LUT directly using OpenCV lens distortion to confirm metric drops.
            map1, map2 = cv2.initUndistortRectifyMap(
                truth.K_air,
                truth.opencv_dist_coeffs,
                None,
                truth.K_air,
                (truth.image_width, truth.image_height),
                cv2.CV_32FC1,
            )
            for p in raw_paths[:2]:
                im = cv2.imread(str(p))
                cv2.imwrite(str(rect_dir / p.name), cv2.remap(im, map1, map2, cv2.INTER_CUBIC))

            m_raw = measure_checkerboard_straightness_px(raw_paths[0], cols=7, rows=5)
            m_rec = measure_checkerboard_straightness_px(rect_dir / raw_paths[0].name, cols=7, rows=5)
            self.assertTrue(m_raw["detected"] and m_rec["detected"])
            self.assertLess(m_rec["rms_straightness_px"], m_raw["rms_straightness_px"])

            out_csv = tmp_path / "kelurusan_2d.csv"
            res = evaluate_2d_straightness_batch(
                tmp_path / "raw", rect_dir, cols=7, rows=5, out_csv=out_csv, distance_label="0.5 m"
            )
            self.assertTrue(out_csv.is_file())
            self.assertTrue(res["chart_path"] and Path(res["chart_path"]).is_file())
            self.assertEqual(len(res["rows"]), 2)

    def test_pose_outlier_filter_catches_isolated_flip_and_keeps_smooth_paths(self) -> None:
        # Build clean 24-view 360-degree look-at-origin extrinsics (w2c).
        exts = []
        up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        target = np.zeros(3, dtype=np.float64)
        for i in range(24):
            ang = math.radians(i * 15.0)
            pos = np.array([math.sin(ang), -0.3, -math.cos(ang)], dtype=np.float64)
            fwd = (target - pos)
            fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, up)
            right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            R = np.stack([right, down, fwd], axis=1)
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = R
            c2w[:3, 3] = pos
            exts.append(np.linalg.inv(c2w)[:3, :])
        ext_arr = np.asarray(exts, dtype=np.float64)

        # Smooth orbit & linear 6-frame sweep must yield zero false positives.
        self.assertEqual(detect_pose_outliers(ext_arr), [])
        self.assertEqual(detect_pose_outliers(ext_arr[:6]), [])

        # Inject isolated 180-deg flip on interior Frame 7 (to Frame 19's spot).
        ext_interior_flip = ext_arr.copy()
        ext_interior_flip[7] = ext_arr[19]
        self.assertEqual(detect_pose_outliers(ext_interior_flip), [7])

        # Inject isolated 180-deg flip on endpoint Frame 0 (to Frame 12's spot).
        ext_endpoint_flip = ext_arr.copy()
        ext_endpoint_flip[0] = ext_arr[12]
        self.assertEqual(detect_pose_outliers(ext_endpoint_flip), [0])

    def test_export_glb_auto_level_floor_flattens_tilted_ground(self) -> None:
        h, w = 48, 64
        depth = np.full((2, h, w), 1.5, dtype=np.float32)
        conf = np.full((2, h, w), 3.0, dtype=np.float32)
        imgs = np.full((2, h, w, 3), 180, dtype=np.uint8)
        K = np.array([[[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]]] * 2, dtype=np.float32)
        # Camera pitched down 18 deg in CV coords (+X right, +Y down, +Z forward) -> Rx(-18 deg) points +Z toward +Y floor.
        tilt = math.radians(18.0)
        R_cam = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(tilt), math.sin(tilt)],
                [0.0, -math.sin(tilt), math.cos(tilt)],
            ],
            dtype=np.float32,
        )
        # Build pixel depth so valid pixels lie strictly on world floor Y = 0.45 (which is tilted 18 deg vs cam).
        us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        rays_c = np.stack([(us - 32.0) / 50.0, (vs - 24.0) / 50.0, np.ones_like(us)], axis=-1)
        w_dirs = rays_c @ R_cam.T
        floor_mask = w_dirs[..., 1] > 0.15
        for view_i in range(2):
            dy = np.where(floor_mask, w_dirs[..., 1], 1.0)
            depth[view_i] = ((0.45 - (-0.3)) / dy).astype(np.float32)
            conf[view_i, ~floor_mask] = 0.0

        exts = np.stack(
            [
                np.linalg.inv(
                    np.block(
                        [
                            [R_cam, np.array([[0.2 * v], [-0.3], [0.0]], dtype=np.float32)],
                            [np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)],
                        ]
                    )
                )[:3, :]
                for v in range(2)
            ],
            axis=0,
        )
        pred = Prediction(
            depth=depth,
            is_metric=0,
            conf=conf,
            intrinsics=K,
            extrinsics=exts,
            processed_images=imgs,
        )
        with tempfile.TemporaryDirectory() as tmp:
            import trimesh

            raw_glb = export_to_glb(
                pred, str(Path(tmp) / "raw"), auto_level_floor=False, export_depth_vis=False
            )
            sc_raw = trimesh.load(raw_glb)
            pc_raw = next(g for g in sc_raw.geometry.values() if isinstance(g, trimesh.points.PointCloud))
            self.assertGreater(float(np.std(np.asarray(pc_raw.vertices)[:, 1])), 0.10)

            out_glb = export_to_glb(
                pred, str(Path(tmp) / "lvl"), auto_level_floor=True, export_depth_vis=False
            )
            sc = trimesh.load(out_glb)
            pc = next(g for g in sc.geometry.values() if isinstance(g, trimesh.points.PointCloud))
            pts = np.asarray(pc.vertices, dtype=np.float64)
            # After leveling, points form a flat horizontal floor so Y std is near zero!
            self.assertLess(float(np.std(pts[:, 1])), 1e-3)

    def test_planarity_curvature_kappa_flat_vs_paraboloid(self) -> None:
        xs, ys = np.meshgrid(np.linspace(-1.0, 1.0, 25), np.linspace(-0.8, 0.8, 25))
        u_flat = xs.ravel()
        v_flat = ys.ravel()
        cam_origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        pts_flat = np.column_stack([u_flat, v_flat, np.full_like(u_flat, 2.0)])
        res_flat = compute_planarity_curvature_kappa(pts_flat, look_from=cam_origin, robust_trim=False)
        self.assertIsNotNone(res_flat["kappa_radial"])
        self.assertLess(abs(res_flat["kappa_radial"]), 1e-4)

        # Concave bowl toward camera (+Z moves farther away, edges come closer to Z=0 -> kappa < 0).
        pts_bowl = np.column_stack([u_flat, v_flat, 2.0 - 0.14 * (u_flat ** 2 + v_flat ** 2)])
        res_bowl = compute_planarity_curvature_kappa(pts_bowl, look_from=cam_origin, robust_trim=False)
        self.assertIsNotNone(res_bowl["kappa_radial"])
        self.assertLess(res_bowl["kappa_radial"], -0.15)

        # Convex dome away from camera -> kappa > 0.
        pts_dome = np.column_stack([u_flat, v_flat, 2.0 + 0.14 * (u_flat ** 2 + v_flat ** 2)])
        res_dome = compute_planarity_curvature_kappa(pts_dome, look_from=cam_origin, robust_trim=False)
        self.assertIsNotNone(res_dome["kappa_radial"])
        self.assertGreater(res_dome["kappa_radial"], 0.15)

        # Scale invariance: multiplying scene + camera positions by 3.7x leaves kappa identical.
        res_scaled = compute_planarity_curvature_kappa(
            pts_bowl * 3.7, look_from=cam_origin * 3.7, robust_trim=False
        )
        self.assertAlmostEqual(res_bowl["kappa_radial"], res_scaled["kappa_radial"], places=4)

    def test_optimal_focal_scale_and_sensitivity_analysis(self) -> None:
        calib = DomePortCalibration(
            image_width=640,
            image_height=480,
            fx=520.0,
            fy=520.0,
            cx=320.0,
            cy=240.0,
            camera_model="OPENCV",
            dist_coeffs=(0.0, 0.0, 0.0, 0.0),
            dome_center_m=(0.008, -0.004, -0.025),
            dome_radius_inner_m=0.055,
            dome_thickness_m=0.004,
            nominal_z_m=1.0,
        )
        opt = find_optimal_focal_scale(calib, crop_margin_pct=5.0)
        self.assertGreaterEqual(opt["optimal_balanced_scale"], 0.80)
        self.assertLessEqual(opt["optimal_balanced_scale"], 1.35)
        self.assertGreater(opt["optimal_balanced_valid_pct"], 90.0)

        sens = analyze_dome_sensitivity(calib, crop_margin_pct=5.0)
        cdx_zero = [r for r in sens["cdx_curve"] if r["delta_mm"] == 0.0][0]
        cdx_shift = [r for r in sens["cdx_curve"] if r["delta_mm"] == 10.0][0]
        self.assertAlmostEqual(cdx_zero["rms_px"], 0.0, places=4)
        self.assertGreater(cdx_shift["rms_px"], 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            png_path = save_sensitivity_and_scale_chart(
                sens, out_png=Path(tmp) / "chart_00b_sensitivitas_dan_skala_s.png", run_title="UnitTest"
            )
            self.assertTrue(Path(png_path).is_file())
            self.assertGreater(Path(png_path).stat().st_size, 10_000)

    def test_export_run_evaluation_emits_planarity_and_sensitivity_artifacts(self) -> None:
        import trimesh

        calib = DomePortCalibration(
            image_width=320,
            image_height=240,
            fx=260.0,
            fy=260.0,
            cx=160.0,
            cy=120.0,
            camera_model="OPENCV",
            dome_center_m=(0.006, 0.0, -0.02),
            dome_radius_inner_m=0.055,
            dome_thickness_m=0.004,
            nominal_z_m=1.0,
        )
        rect = DomeRectifier(calib, crop_margin_pct=5.0)
        xs, ys = np.meshgrid(np.linspace(-1.2, 1.2, 24), np.linspace(-1.0, 1.0, 24))
        xf, zf = xs.ravel(), ys.ravel()
        pts_flat = np.column_stack([xf, np.zeros_like(xf), zf])
        pts_bowed = np.column_stack([xf, 0.12 * (xf ** 2 + zf ** 2), zf])

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "synthetic_run"
            for sub, cloud in (("air0_raw", pts_bowed), ("air1_rectified", pts_flat)):
                sdir = run_dir / sub
                sdir.mkdir(parents=True, exist_ok=True)
                sc = trimesh.Scene()
                sc.add_geometry(trimesh.points.PointCloud(cloud))
                sc.export(sdir / "scene.glb")

            calib.to_json(run_dir / "air1_rectified" / "calibration_used.json")
            (run_dir / "air1_rectified" / "rectification_metadata.json").write_text(
                json.dumps(rect.metadata_dict(), indent=2), encoding="utf-8"
            )

            res = export_run_evaluation_csvs(run_dir)
            self.assertIn("sensitivity_csv", res["files"])
            self.assertTrue(Path(res["files"]["sensitivity_csv"]).is_file())
            self.assertTrue(Path(res["charts"]["sensitivity_chart"]).is_file())
            self.assertTrue(Path(res["charts"]["planarity_chart"]).is_file())

            row_air0 = res["summary_rows"][0]
            row_air1 = res["summary_rows"][1]
            self.assertIsNotNone(row_air0["Bidang0_Kappa_Radial"])
            self.assertIsNotNone(row_air1["Bidang0_Kappa_Radial"])
            self.assertLess(abs(row_air1["Bidang0_Abs_Kappa"]), abs(row_air0["Bidang0_Abs_Kappa"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)

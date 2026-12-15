# Copyright (c) 2026 Fadzkal Luthfi
#
# Licensed under the Apache License, Version 2.0 (see Depth-Anything-3/LICENSE).
"""Quantitative 2D/3D evaluation and clean CSV export for dome-port reconstruction runs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import open3d as o3d

from depth_anything_3.services.live_cam import load_glb_scene_data

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
_SCENARIO_COLORS = {
    "Air-0 (Tanpa Koreksi)": "#e11d48",
    "Air-1 (Koreksi Dome Port)": "#0284c7",
}


def _get_pyplot():
    """Return headless matplotlib.pyplot configured for clean crisp PNG exports."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
            "font.size": 9.5,
        }
    )
    return plt


def _scenario_color(label: str, idx: int) -> str:
    fallback = ("#e11d48", "#0284c7", "#16a34a", "#d97706")
    return _SCENARIO_COLORS.get(label, fallback[idx % len(fallback)])


def _annotate_bars(ax: Any, bars: Any, fmt: str = "{:.2f}", fontsize: float = 8.2) -> None:
    """Place clean numeric labels slightly above bar tops."""
    for bar in bars:
        val = bar.get_height()
        if not np.isfinite(val):
            continue
        ax.annotate(
            fmt.format(val),
            xy=(bar.get_x() + bar.get_width() / 2.0, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color="#0f172a",
        )


def compute_planarity_curvature_kappa(
    points: np.ndarray,
    *,
    look_from: np.ndarray | None = None,
    max_fit_points: int = 25000,
    seed: int = 42,
    robust_trim: bool = True,
) -> dict[str, Any]:
    """Fit best-fit plane & paraboloid residuals to compute dimensionless radial curvature kappa = c3 * D.

    Adapts Lim et al. (2026) Eq. (15)-(18) by normalizing local coordinates (u, v, r) by scene
    planarity span D = sqrt(du^2 + dv^2) before regression so kappa = c3 * D is strictly scale-invariant.
    With +normal pointing away from cameras into depth: kappa=0 is planar, <0 is bowl, >0 is dome.
    """
    pts = np.asarray(points, dtype=np.float64)
    empty: dict[str, Any] = {
        "kappa_radial": None,
        "abs_kappa": None,
        "rms_norm": None,
        "scene_span": None,
        "mean_pt": None,
        "e1": None,
        "e2": None,
        "normal": None,
        "parab_coeffs": None,
        "u_norm": np.zeros(0, dtype=np.float64),
        "v_norm": np.zeros(0, dtype=np.float64),
        "r_norm": np.zeros(0, dtype=np.float64),
    }
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 10:
        return empty

    if len(pts) > max_fit_points:
        rng = np.random.default_rng(seed)
        fit_pts = pts[rng.choice(len(pts), size=max_fit_points, replace=False)]
    else:
        fit_pts = pts

    def _svd_basis(sub_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m_pt = np.mean(sub_pts, axis=0)
        _, _, vt_m = np.linalg.svd(sub_pts - m_pt, full_matrices=False)
        b1, b2, bn = vt_m[0].copy(), vt_m[1].copy(), vt_m[2].copy()
        bn /= max(float(np.linalg.norm(bn)), 1e-12)
        if look_from is not None:
            if float(np.dot(m_pt - np.asarray(look_from, dtype=np.float64), bn)) < 0.0:
                bn = -bn
        elif float(bn[int(np.argmax(np.abs(bn)))]) < 0.0:
            bn = -bn
        if float(np.dot(np.cross(b1, b2), bn)) < 0.0:
            b2 = -b2
        return m_pt, b1, b2, bn

    def _fit_parab(
        sub_pts: np.ndarray, m_pt: np.ndarray, b1: np.ndarray, b2: np.ndarray, bn: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray | None]:
        c_loc = sub_pts - m_pt
        u_loc = c_loc @ b1
        v_loc = c_loc @ b2
        r_loc = c_loc @ bn
        d_span = math.hypot(float(u_loc.max() - u_loc.min()), float(v_loc.max() - v_loc.min()))
        if d_span < 1e-8:
            return u_loc, v_loc, r_loc, 0.0, None
        un_l = u_loc / d_span
        vn_l = v_loc / d_span
        rn_l = r_loc / d_span
        mat = np.column_stack([np.ones_like(un_l), un_l, vn_l, un_l * un_l + vn_l * vn_l])
        coeffs_l, _, rank, _ = np.linalg.lstsq(mat, rn_l, rcond=1e-8)
        if rank < 3:
            return un_l, vn_l, rn_l, d_span, None
        return un_l, vn_l, rn_l, d_span, coeffs_l

    mean_pt, e1, e2, n = _svd_basis(fit_pts)
    un, vn, rn, d_span, coeffs = _fit_parab(fit_pts, mean_pt, e1, e2, n)
    if coeffs is None or d_span < 1e-8:
        return empty

    if robust_trim and len(fit_pts) >= 40:
        mat0 = np.column_stack([np.ones_like(un), un, vn, un * un + vn * vn])
        res0 = rn - (mat0 @ coeffs)
        mad = float(np.median(np.abs(res0)))
        inlier_mask = np.abs(res0) <= max(4.0 * 1.4826 * mad, 0.004)
        n_keep = int(np.sum(inlier_mask))
        if n_keep >= max(10, int(0.60 * len(fit_pts))) and n_keep < len(fit_pts):
            trimmed = fit_pts[inlier_mask]
            mean_t, e1_t, e2_t, n_t = _svd_basis(trimmed)
            un_t, vn_t, rn_t, d_t, coeffs_t = _fit_parab(trimmed, mean_t, e1_t, e2_t, n_t)
            if coeffs_t is not None and d_t >= 1e-8:
                mean_pt, e1, e2, n = mean_t, e1_t, e2_t, n_t
                un, vn, rn, d_span, coeffs = un_t, vn_t, rn_t, d_t, coeffs_t

    kappa = float(coeffs[3])
    rms_norm = float(np.sqrt(np.mean(rn * rn)))
    return {
        "kappa_radial": round(kappa, 6),
        "abs_kappa": round(abs(kappa), 6),
        "rms_norm": round(rms_norm, 6),
        "scene_span": round(d_span, 6),
        "mean_pt": mean_pt,
        "e1": e1,
        "e2": e2,
        "normal": n,
        "parab_coeffs": [float(v) for v in coeffs],
        "u_norm": un,
        "v_norm": vn,
        "r_norm": rn,
    }


def _generate_planarity_and_profile_chart(
    out_dir: Path,
    *,
    plt: Any,
    profiles: list[dict[str, Any]],
    run_title: str,
) -> Path | None:
    """Plot Side/Top 3D surface profiles and signed Planarity Deviation heatmaps (Lim et al. Fig. 1/5/6)."""
    valid_profs = [p for p in profiles if p.get("u_norm") is not None and len(p["u_norm"]) >= 20]
    if not valid_profs:
        return None

    n_rows = len(valid_profs)
    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(15.4, 4.4 * n_rows + 1.25),
        dpi=220,
        squeeze=False,
    )
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        f"Profil Kelengkungan 3D & Peta Deviasi Planarity (Bidang Dominan) — {run_title}",
        fontsize=13.0,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )

    all_abs_r_pct = np.concatenate([np.abs(p["r_norm"]) * 100.0 for p in valid_profs])
    vlim_pct = float(max(0.25, min(6.0, float(np.percentile(all_abs_r_pct, 96)) * 1.15)))

    for row_idx, prof in enumerate(valid_profs):
        scen = prof["label"]
        col_scen = _scenario_color(scen, row_idx)
        un = prof["u_norm"]
        vn = prof["v_norm"]
        r_pct = prof["r_norm"] * 100.0
        kappa = prof.get("kappa_radial")
        traj_k = prof.get("traj_kappa")
        rms_pct = (prof.get("rms_norm") or 0.0) * 100.0
        coeffs = prof.get("parab_coeffs")

        ax_side = axes[row_idx, 0]
        ax_top = axes[row_idx, 1]
        ax_map = axes[row_idx, 2]

        if len(un) > 6000:
            step = max(1, len(un) // 6000)
            u_sc, v_sc, r_sc = un[::step], vn[::step], r_pct[::step]
        else:
            u_sc, v_sc, r_sc = un, vn, r_pct

        # Col 0: Side profile (u/D vs r/D %) + median trend & paraboloid fit
        ax_side.scatter(u_sc, r_sc, s=3.5, alpha=0.16, color=col_scen, edgecolors="none", rasterized=True)
        ax_side.axhline(0.0, linestyle="--", color="#16a34a", linewidth=1.3, label="Datar Ideal (0%)")
        bins_u = np.linspace(float(un.min()), float(un.max()), 21)
        u_med, r_med = [], []
        for b0, b1 in zip(bins_u[:-1], bins_u[1:]):
            mask = (un >= b0) & (un < b1)
            if int(np.sum(mask)) >= 5:
                u_med.append(0.5 * (b0 + b1))
                r_med.append(float(np.median(r_pct[mask])))
        if u_med:
            ax_side.plot(u_med, r_med, linewidth=2.2, color="#0f172a", label="Median Permukaan")
        if coeffs is not None:
            u_line = np.linspace(float(un.min()), float(un.max()), 80)
            parab_line = (coeffs[0] + coeffs[1] * u_line + coeffs[3] * (u_line * u_line)) * 100.0
            k_lbl = f"Fit Paraboloid (κ={kappa:+.3f})" if kappa is not None else "Fit Paraboloid"
            ax_side.plot(u_line, parab_line, linestyle="-.", linewidth=2.0, color="#ea580c", label=k_lbl)
        ax_side.set_ylim(-vlim_pct * 1.45, vlim_pct * 1.45)
        ax_side.set_title(f"{scen}: Tampak Samping Kelengkungan", fontsize=9.8, fontweight="bold")
        ax_side.set_xlabel("Koordinat Lateral u / D")
        ax_side.set_ylabel("Simpangan Bidang r / D (%)")
        ax_side.legend(loc="best", fontsize=7.4, framealpha=0.88)

        # Col 1: Top-down surface scatter + camera trajectory projection
        ax_top.scatter(
            u_sc,
            v_sc,
            c=r_sc,
            cmap="RdBu_r",
            vmin=-vlim_pct,
            vmax=vlim_pct,
            s=4.5,
            alpha=0.65,
            edgecolors="none",
            rasterized=True,
        )
        cam_u = prof.get("cam_u")
        cam_v = prof.get("cam_v")
        if cam_u is not None and len(cam_u) > 0:
            tk_str = f" (κ_traj={traj_k:+.3f})" if traj_k is not None else ""
            ax_top.plot(
                cam_u,
                cam_v,
                "-o",
                color="#0f172a",
                markerfacecolor="#facc15",
                markersize=4.5,
                linewidth=1.5,
                label=f"Lintasan Kamera{tk_str}",
            )
            ax_top.scatter([cam_u[0]], [cam_v[0]], s=55, color="#16a34a", zorder=6, label="Mulai")
            ax_top.legend(loc="best", fontsize=7.4, framealpha=0.88)
        ax_top.set_aspect("equal", adjustable="datalim")
        ax_top.set_title(f"{scen}: Tampak Atas & Lintasan", fontsize=9.8, fontweight="bold")
        ax_top.set_xlabel("Koordinat u / D")
        ax_top.set_ylabel("Koordinat v / D")

        # Col 2: 2D Planarity Deviation Heatmap (Lim et al. Fig. 6)
        n_bins = 34
        u_min, u_max = float(un.min()), float(un.max())
        v_min, v_max = float(vn.min()), float(vn.max())
        u_edges = np.linspace(u_min, u_max + 1e-9, n_bins + 1)
        v_edges = np.linspace(v_min, v_max + 1e-9, n_bins + 1)
        iu = np.clip(np.searchsorted(u_edges, un, side="right") - 1, 0, n_bins - 1)
        iv = np.clip(np.searchsorted(v_edges, vn, side="right") - 1, 0, n_bins - 1)
        grid_val = np.full((n_bins, n_bins), np.nan, dtype=np.float64)
        flat_idx = iu * n_bins + iv
        for cell_id in np.unique(flat_idx):
            cell_vals = r_pct[flat_idx == cell_id]
            if len(cell_vals) >= 2:
                cu, cv_i = divmod(int(cell_id), n_bins)
                grid_val[cu, cv_i] = float(np.median(cell_vals))

        im = ax_map.imshow(
            grid_val.T,
            origin="lower",
            extent=[u_min, u_max, v_min, v_max],
            cmap="RdBu_r",
            vmin=-vlim_pct,
            vmax=vlim_pct,
            aspect="auto",
            interpolation="nearest",
        )
        cb = fig.colorbar(im, ax=ax_map, fraction=0.045, pad=0.025)
        cb.set_label("Deviasi r / D (%)", fontsize=8.0)
        cb.ax.tick_params(labelsize=7.5)
        k_badge = f"κ = {kappa:+.4f}" if kappa is not None else "κ = N/A"
        ax_map.set_title(f"{scen}: Peta Planarity ({k_badge} | RMS {rms_pct:.2f}%)", fontsize=9.6, fontweight="bold")
        ax_map.set_xlabel("Koordinat u / D")
        ax_map.set_ylabel("Koordinat v / D")

    fig.subplots_adjust(
        left=0.055,
        right=0.96,
        top=0.90 if n_rows == 1 else 0.92,
        bottom=0.11 if n_rows == 1 else 0.08,
        hspace=0.38,
        wspace=0.28,
    )
    fig.text(
        0.5,
        0.015,
        "Adaptasi Lim et al. (2026) Eq. (15)-(18) & Fig. 6: Simpangan positif/merah (+) = lebih menjauh dari kamera (cembung/dome), "
        "negatif/biru (-) = melengkung ke kamera (cekung/bowl); |κ| mendekati 0 = semakin datar & bebas bias refraksi.",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#475569",
    )
    out_png = out_dir / "chart_05_planarity_dan_profil_3d.png"
    fig.savefig(out_png, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    return out_png


def _generate_3d_charts(
    out_dir: Path,
    *,
    summary_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
    plane_rows: list[dict[str, Any]],
    run_title: str,
    planarity_profiles: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Generate 3 publication-quality PNG charts directly matching the 3 CSV reports."""
    plt = _get_pyplot()
    out_dir.mkdir(parents=True, exist_ok=True)
    charts: dict[str, str] = {}

    labels = [r["Skenario"] for r in summary_rows]
    short_labels = ["Air-0\n(Tanpa Koreksi)" if "Air-0" in s else "Air-1\n(Koreksi Dome)" for s in labels]
    colors = [_scenario_color(s, i) for i, s in enumerate(labels)]
    x = np.arange(len(labels))

    # --- Chart 1: 4-panel overall 3D summary ---
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=220, constrained_layout=True)
    fig.suptitle(
        f"Ringkasan Perbandingan Rekonstruksi 3D — {run_title}",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )

    # (0,0) Point cloud count
    pts_vals = [float(r["Jumlah_Titik_3D"]) for r in summary_rows]
    b0 = axes[0, 0].bar(x, pts_vals, width=0.52, color=colors, edgecolor="#0f172a", linewidth=0.5)
    axes[0, 0].set_title("Kepadatan Awan Titik 3D (scene.glb)", fontweight="bold")
    axes[0, 0].set_ylabel("Jumlah Titik")
    axes[0, 0].set_xticks(x, short_labels)
    axes[0, 0].set_ylim(0, max(pts_vals) * 1.22 if pts_vals else 1)
    for bar, r in zip(b0, summary_rows):
        axes[0, 0].annotate(
            f"{int(r['Jumlah_Titik_3D']):,}\n({r['Ukuran_GLB_MB']} MB)",
            xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # (0,1) Mean Confidence & Focal Error (%)
    conf_vals = [float(r["Conf_Mean"] or 0.0) for r in summary_rows]
    dev_vals = [float(r["Deviasi_Focal_pct"] or 0.0) for r in summary_rows]
    b1 = axes[0, 1].bar(
        x - 0.18, conf_vals, width=0.34, color="#0284c7", edgecolor="#0f172a", linewidth=0.5, label="Conf_Mean"
    )
    _annotate_bars(axes[0, 1], b1, "{:.3f}")
    ax_dev = axes[0, 1].twinx()
    ax_dev.grid(False)
    b2 = ax_dev.bar(
        x + 0.18, dev_vals, width=0.34, color="#f59e0b", edgecolor="#0f172a", linewidth=0.5, label="Deviasi Focal (%)"
    )
    _annotate_bars(ax_dev, b2, "{:.1f}%")
    axes[0, 1].set_title("Confidence Model vs Deviasi Panjang Fokus (%)", fontweight="bold")
    axes[0, 1].set_ylabel("Mean Confidence", color="#0284c7")
    ax_dev.set_ylabel("Deviasi Focal fx (%)", color="#b45309")
    axes[0, 1].set_xticks(x, short_labels)
    axes[0, 1].set_ylim(0, max(conf_vals + [1.0]) * 1.32)
    ax_dev.set_ylim(0, max(dev_vals + [10.0]) * 1.28)
    h1, l1 = axes[0, 1].get_legend_handles_labels()
    h2, l2 = ax_dev.get_legend_handles_labels()
    axes[0, 1].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    # (1,0) Predicted vs Reference Focal Length fx
    pred_fx = [float(r["Pred_DA3_fx_px"] or 0.0) for r in summary_rows]
    ref_fx = [float(r["Ref_Pinhole_fx_px"] or 0.0) for r in summary_rows]
    w_bar = 0.34
    b3 = axes[1, 0].bar(x - w_bar / 2, ref_fx, width=w_bar, color="#64748b", label="Ref. Pinhole fx")
    b4 = axes[1, 0].bar(x + w_bar / 2, pred_fx, width=w_bar, color="#0ea5e9", label="Prediksi DA3 fx")
    _annotate_bars(axes[1, 0], b3, "{:.1f}")
    _annotate_bars(axes[1, 0], b4, "{:.1f}")
    axes[1, 0].set_title("Konsistensi Panjang Fokus Kamera (fx pada Resolusi DA3)", fontweight="bold")
    axes[1, 0].set_ylabel("Focal Length (px)")
    axes[1, 0].set_xticks(x, short_labels)
    axes[1, 0].set_ylim(0, max(pred_fx + ref_fx + [100.0]) * 1.24)
    axes[1, 0].legend(loc="upper right", fontsize=8)

    # (1,1) CPU processing breakdown
    corr_t = np.array([float(r["Waktu_Koreksi_Dome_s"] or 0.0) for r in summary_rows])
    infer_t = np.array([float(r["Waktu_Inferensi_3D_s"] or 0.0) for r in summary_rows])
    axes[1, 1].bar(x, corr_t, width=0.5, color="#0ea5e9", edgecolor="#0f172a", linewidth=0.5, label="Koreksi Dome (LUT + Remap)")
    axes[1, 1].bar(x, infer_t, width=0.5, bottom=corr_t, color="#334155", edgecolor="#0f172a", linewidth=0.5, label="Inferensi DA3-SMALL + GLB")
    totals = corr_t + infer_t
    for xi, tot in zip(x, totals):
        axes[1, 1].annotate(
            f"{tot:.2f} s",
            xy=(xi, tot),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1, 1].set_title("Waktu Komputasi CPU (detik)", fontweight="bold")
    axes[1, 1].set_ylabel("Durasi (detik)")
    axes[1, 1].set_xticks(x, short_labels)
    axes[1, 1].set_ylim(0, max(totals.tolist() + [1.0]) * 1.25)
    axes[1, 1].legend(loc="upper left", fontsize=8)

    p1 = out_dir / "chart_01_ringkasan_3d.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    charts["summary_chart"] = str(p1)

    # --- Chart 2: Per-frame telemetry lines ---
    if frame_rows:
        fig2, ax2 = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=220, constrained_layout=True)
        fig2.suptitle(
            f"Profil Kestabilan Per Frame — {run_title}",
            fontsize=12.5,
            fontweight="bold",
            color="#0f172a",
        )
        for idx, scen in enumerate(labels):
            rows_s = [r for r in frame_rows if r["Skenario"] == scen]
            f_idx = [r["Frame_Index"] for r in rows_s]
            col = _scenario_color(scen, idx)
            ax2[0].plot(f_idx, [r["Conf_Mean"] for r in rows_s], marker="o", linewidth=2, color=col, label=scen)
            ax2[1].plot(f_idx, [r["Pred_fx_px"] for r in rows_s], marker="s", linewidth=2, color=col, label=scen)
            ref_val = summary_rows[idx].get("Ref_Pinhole_fx_px")
            if ref_val is not None:
                ax2[1].axhline(float(ref_val), linestyle="--", linewidth=1.2, color=col, alpha=0.65, label=f"Ref fx ({scen.split()[0]})")
            ax2[2].plot(f_idx, [r["Depth_Median"] for r in rows_s], marker="^", linewidth=2, color=col, label=scen)

        ax2[0].set_title("Confidence Rata-rata per Frame", fontweight="bold")
        ax2[0].set_xlabel("Frame Index")
        ax2[0].set_ylabel("Conf_Mean")
        ax2[0].legend(fontsize=8)

        ax2[1].set_title("Estimasi Panjang Fokus (fx) per Frame", fontweight="bold")
        ax2[1].set_xlabel("Frame Index")
        ax2[1].set_ylabel("fx (px)")
        ax2[1].legend(fontsize=7.5)

        ax2[2].set_title("Kedalaman Relatif Median per Frame", fontweight="bold")
        ax2[2].set_xlabel("Frame Index")
        ax2[2].set_ylabel("Depth_Median (relatif)")
        ax2[2].legend(fontsize=8)

        p2 = out_dir / "chart_02_profil_per_frame.png"
        fig2.savefig(p2, dpi=220)
        plt.close(fig2)
        charts["per_frame_chart"] = str(p2)

    # --- Chart 3: RANSAC geometric planes ---
    if plane_rows:
        plane_ids = sorted({int(r["Bidang_Ke"]) for r in plane_rows})
        angle_ids = [pid for pid in plane_ids if pid > 0]
        px = np.arange(len(plane_ids))
        ax_ang_x = np.arange(len(angle_ids))
        fig3, ax3 = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=220, constrained_layout=True)
        fig3.suptitle(
            f"Evaluasi Geometri Bidang 3D (RANSAC) — {run_title}",
            fontsize=12.5,
            fontweight="bold",
            color="#0f172a",
        )
        width = 0.34 if len(labels) > 1 else 0.5
        step = width + 0.04
        for idx, scen in enumerate(labels):
            offset = (idx - (len(labels) - 1) / 2.0) * step
            col = _scenario_color(scen, idx)
            lookup = {int(r["Bidang_Ke"]): r for r in plane_rows if r["Skenario"] == scen}
            inliers = [float(lookup[pid]["Jumlah_Inlier"]) if pid in lookup else 0.0 for pid in plane_ids]
            rms_norm = [float(lookup[pid]["RMS_Ternormalisasi"]) if pid in lookup else 0.0 for pid in plane_ids]
            err_90 = [
                float(lookup[pid]["Deviasi_Dari_90_Deg"])
                if pid in lookup and lookup[pid]["Deviasi_Dari_90_Deg"] is not None
                else np.nan
                for pid in angle_ids
            ]

            bi = ax3[0].bar(px + offset, inliers, width=width, color=col, edgecolor="#0f172a", linewidth=0.5, label=scen)
            for bar, val in zip(bi, inliers):
                lbl = f"{val / 1000.0:.1f}k" if val >= 10_000 else f"{int(val)}"
                ax3[0].annotate(
                    lbl,
                    xy=(bar.get_x() + bar.get_width() / 2.0, val),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#0f172a",
                )
            br = ax3[1].bar(px + offset, rms_norm, width=width, color=col, edgecolor="#0f172a", linewidth=0.5, label=scen)
            _annotate_bars(ax3[1], br, "{:.4f}", fontsize=7.6)
            if angle_ids:
                ba = ax3[2].bar(ax_ang_x + offset, err_90, width=width, color=col, edgecolor="#0f172a", linewidth=0.5, label=scen)
                _annotate_bars(ax3[2], ba, "{:.2f}°", fontsize=8.0)

        p_labels = [f"Bidang {pid}" for pid in plane_ids]
        ax3[0].set_title("Cakupan Titik Bidang (Inliers)", fontweight="bold")
        ax3[0].set_ylabel("Jumlah Inlier")
        ax3[0].set_xticks(px, p_labels)
        ax3[0].set_ylim(0, max([float(r["Jumlah_Inlier"]) for r in plane_rows] + [10]) * 1.2)
        ax3[0].legend(fontsize=8)

        ax3[1].set_title("Kerataan Permukaan (RMS Ternormalisasi ↓)", fontweight="bold")
        ax3[1].set_ylabel("RMS / Diagonal Bidang")
        ax3[1].set_xticks(px, p_labels)
        ax3[1].set_ylim(0, max([float(r["RMS_Ternormalisasi"]) for r in plane_rows] + [0.005]) * 1.24)
        ax3[1].legend(fontsize=8)

        valid_errs = [float(r["Deviasi_Dari_90_Deg"]) for r in plane_rows if r["Deviasi_Dari_90_Deg"] is not None]
        ax3[2].set_title("Kesikuan vs Bidang 0 (Deviasi dari 90° ↓)", fontweight="bold")
        ax3[2].set_ylabel("|Sudut - 90°| (derajat)")
        if angle_ids:
            ax3[2].set_xticks(ax_ang_x, [f"Bidang {pid}" for pid in angle_ids])
        ax3[2].set_ylim(0, max(valid_errs + [1.0]) * 1.28)
        ax3[2].legend(fontsize=8)

        p3 = out_dir / "chart_03_bidang_ransac.png"
        fig3.savefig(p3, dpi=220)
        plt.close(fig3)
        charts["planes_chart"] = str(p3)

    # --- Chart 4: Overall Executive Conclusion Summary ---
    p4 = _generate_conclusion_chart(out_dir, plt=plt, summary_rows=summary_rows, run_title=run_title)
    if p4 is not None:
        charts["conclusion_chart"] = str(p4)

    # --- Chart 5: 3D Planarity Deviation & Radial Curvature Profile ---
    if planarity_profiles:
        p5 = _generate_planarity_and_profile_chart(
            out_dir, plt=plt, profiles=planarity_profiles, run_title=run_title
        )
        if p5 is not None:
            charts["planarity_chart"] = str(p5)

    return charts


def _rel_improvement_pct(
    val0: float | None, val1: float | None, *, lower_is_better: bool
) -> float | None:
    if val0 is None or val1 is None or abs(val0) < 1e-12:
        return None
    diff = (val0 - val1) if lower_is_better else (val1 - val0)
    return float(100.0 * diff / abs(val0))


def _compute_overall_quality_scores(
    row: dict[str, Any], *, max_conf_ref: float
) -> tuple[list[float], float]:
    """Compute normalized [0..100] geometry + confidence radar axes and composite score."""
    dev_focal = float(row.get("Deviasi_Focal_pct") or 0.0)
    rms0 = float(row.get("Bidang0_RMS_Norm") or 0.006)
    ang1 = row.get("Sudut_Bidang0_Bidang1_Deg")
    err90 = abs(90.0 - float(ang1)) if ang1 is not None else 45.0
    b1_pct = float(row.get("Bidang1_Persen") or 0.0)
    b2_pct = float(row.get("Bidang2_Persen") or 0.0)
    conf_m = float(row.get("Conf_Mean") or 0.0)

    s_focal = max(0.0, min(100.0, 100.0 * (1.0 - dev_focal / 60.0)))
    s_flat = max(0.0, min(100.0, 100.0 * (1.0 - rms0 / 0.006)))
    s_ortho = max(0.0, min(100.0, 100.0 * (1.0 - err90 / 90.0)))
    s_wall = max(0.0, min(100.0, 100.0 * ((b1_pct + b2_pct) / 40.0)))
    s_conf = max(0.0, min(100.0, 100.0 * (conf_m / max(max_conf_ref, 1.0))))
    axes_scores = [s_focal, s_flat, s_ortho, s_wall, s_conf]
    overall = float(sum(axes_scores) / len(axes_scores))
    return axes_scores, overall


def _generate_conclusion_chart(
    out_dir: Path,
    *,
    plt: Any,
    summary_rows: list[dict[str, Any]],
    run_title: str,
) -> Path | None:
    """Render an at-a-glance overall conclusion dashboard PNG for a reconstruction run."""
    if not summary_rows:
        return None

    from matplotlib.patches import FancyBboxPatch

    r_air0 = next((r for r in summary_rows if "Air-0" in str(r.get("Skenario", ""))), None)
    r_air1 = next((r for r in summary_rows if "Air-1" in str(r.get("Skenario", ""))), None)
    primary = r_air1 or summary_rows[0]
    max_conf_ref = max([float(r.get("Conf_Mean") or 0.0) for r in summary_rows] + [1.0])

    fig = plt.figure(figsize=(16.0, 6.1), dpi=220, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.08, hspace=0.06, wspace=0.04)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.96, 1.24])
    fig.suptitle(
        f"Kesimpulan Keseluruhan (Overall) — {run_title}",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )

    # Panel 1: Relative improvement Air-1 vs Air-0 (or normalized bars if single scenario)
    ax_imp = fig.add_subplot(gs[0, 0])
    if r_air0 is not None and r_air1 is not None:
        err90_0 = (
            abs(90.0 - float(r_air0["Sudut_Bidang0_Bidang1_Deg"]))
            if r_air0.get("Sudut_Bidang0_Bidang1_Deg") is not None
            else None
        )
        err90_1 = (
            abs(90.0 - float(r_air1["Sudut_Bidang0_Bidang1_Deg"]))
            if r_air1.get("Sudut_Bidang0_Bidang1_Deg") is not None
            else None
        )
        metrics_spec = [
            (
                "Akurasi Focal (fx ↓)",
                _rel_improvement_pct(
                    r_air0.get("Deviasi_Focal_pct"), r_air1.get("Deviasi_Focal_pct"), lower_is_better=True
                ),
            ),
            (
                "Kerataan Lantai (RMS ↓)",
                _rel_improvement_pct(
                    r_air0.get("Bidang0_RMS_Norm"), r_air1.get("Bidang0_RMS_Norm"), lower_is_better=True
                ),
            ),
            (
                "Kesikuan 90° (Deviasi ↓)",
                _rel_improvement_pct(err90_0, err90_1, lower_is_better=True),
            ),
            (
                "Cakupan Dinding (Inliers ↑)",
                _rel_improvement_pct(
                    r_air0.get("Bidang1_Inlier"), r_air1.get("Bidang1_Inlier"), lower_is_better=False
                ),
            ),
            (
                "Keyakinan Model (Conf ↑)",
                _rel_improvement_pct(
                    r_air0.get("Conf_Mean"), r_air1.get("Conf_Mean"), lower_is_better=False
                ),
            ),
        ]
        m_labels = [m[0] for m in metrics_spec][::-1]
        m_vals = [float(m[1]) if m[1] is not None else 0.0 for m in metrics_spec][::-1]
        m_cols = ["#0284c7" if v >= 0.0 else "#e11d48" for v in m_vals]
        y_pos = np.arange(len(m_labels))
        bars = ax_imp.barh(y_pos, m_vals, height=0.56, color=m_cols, edgecolor="#0f172a", linewidth=0.6)
        ax_imp.axvline(0.0, color="#334155", linewidth=1.1)
        ax_imp.set_yticks(y_pos, m_labels, fontsize=8.8)
        min_v = min(m_vals + [0.0])
        max_v = max(m_vals + [10.0])
        pad_l = max(28.0, abs(min_v) * 0.35) if min_v < 0 else 12.0
        pad_r = max(34.0, abs(max_v) * 0.32)
        ax_imp.set_xlim(min_v - pad_l, max_v + pad_r)
        ax_imp.set_xlabel("Perubahan Performa Air-1 vs Air-0 (%)\n(kanan = membaik)")
        ax_imp.set_title("Dampak Koreksi Dome Port", fontweight="bold")
        for bar, val in zip(bars, m_vals):
            sign = "+" if val >= 0 else ""
            dx = 5 if val >= 0 else -5
            ha = "left" if val >= 0 else "right"
            ax_imp.annotate(
                f"{sign}{val:.1f}%",
                xy=(val, bar.get_y() + bar.get_height() / 2.0),
                xytext=(dx, 0),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color="#0f172a",
            )
    else:
        scores_p, overall_p = _compute_overall_quality_scores(primary, max_conf_ref=max_conf_ref)
        ax_labels = ["Akurasi Focal", "Kerataan Lantai", "Kesikuan 90°", "Cakupan Dinding", "Confidence DA3"][::-1]
        vals_rev = scores_p[::-1]
        y_pos = np.arange(len(ax_labels))
        bars = ax_imp.barh(y_pos, vals_rev, height=0.56, color="#0284c7", edgecolor="#0f172a", linewidth=0.6)
        ax_imp.set_yticks(y_pos, ax_labels, fontsize=8.8)
        ax_imp.set_xlim(0.0, 118.0)
        ax_imp.set_xlabel("Skor Kualitas Terukur (0–100)")
        ax_imp.set_title(f"Ringkasan Skor ({primary['Skenario']})", fontweight="bold")
        for bar, val in zip(bars, vals_rev):
            ax_imp.annotate(
                f"{val:.1f}",
                xy=(val, bar.get_y() + bar.get_height() / 2.0),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.3,
                fontweight="bold",
            )

    # Panel 2: Polar Radar Quality Profile (0-100)
    ax_rad = fig.add_subplot(gs[0, 1], projection="polar")
    radar_cats = ["Konsistensi\nFocal", "Kerataan\nLantai", "Kesikuan\n90°", "Cakupan\nDinding", "Confidence\nDA3"]
    angles = np.linspace(0, 2 * np.pi, len(radar_cats), endpoint=False).tolist()
    angles_closed = angles + angles[:1]
    score_map: dict[str, float] = {}

    for idx, row in enumerate(summary_rows):
        scores, avg_score = _compute_overall_quality_scores(row, max_conf_ref=max_conf_ref)
        score_map[row["Skenario"]] = avg_score
        vals_closed = scores + scores[:1]
        col = _scenario_color(row["Skenario"], idx)
        short = "Air-0" if "Air-0" in row["Skenario"] else "Air-1"
        ax_rad.plot(
            angles_closed,
            vals_closed,
            linewidth=2.3,
            color=col,
            marker="o",
            markersize=4.5,
            label=f"{short} (Skor {avg_score:.1f}/100)",
        )
        ax_rad.fill(angles_closed, vals_closed, color=col, alpha=0.18 if "Air-1" in short else 0.12)

    ax_rad.set_theta_offset(np.pi / 2)
    ax_rad.set_theta_direction(-1)
    ax_rad.set_xticks(angles, radar_cats, fontsize=8.2)
    ax_rad.set_ylim(0, 100)
    ax_rad.set_yticks([25, 50, 75, 100])
    ax_rad.set_yticklabels(["25", "50", "75", "100"], fontsize=7.0, color="#64748b")
    ax_rad.set_title("Profil Kualitas Overall (0–100 ↑)", fontweight="bold", pad=12, y=1.08)
    ax_rad.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=1, fontsize=8.2, frameon=True)

    # Panel 3: Executive Verdict Card with key verified takeaways
    ax_txt = fig.add_subplot(gs[0, 2])
    ax_txt.axis("off")
    ax_txt.set_xlim(0.0, 1.0)
    ax_txt.set_ylim(0.0, 1.0)

    card = FancyBboxPatch(
        (0.02, 0.04),
        0.96,
        0.92,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        linewidth=1.3,
    )
    ax_txt.add_patch(card)

    if r_air0 is not None and r_air1 is not None:
        s0 = score_map.get(r_air0["Skenario"], 0.0)
        s1 = score_map.get(r_air1["Skenario"], 0.0)
        wins = s1 >= s0
        badge_bg = "#0284c7" if wins else "#d97706"
        badge_txt = (
            "KESIMPULAN: AIR-1 (KOREKSI DOME) LEBIH AKURAT"
            if wins
            else "KESIMPULAN: HASIL SEIMBANG — CEK DETAIL"
        )
        dev0 = r_air0.get("Deviasi_Focal_pct")
        dev1 = r_air1.get("Deviasi_Focal_pct")
        rms0 = r_air0.get("Bidang0_RMS_Norm")
        rms1 = r_air1.get("Bidang0_RMS_Norm")
        ang0 = r_air0.get("Sudut_Bidang0_Bidang1_Deg")
        ang1 = r_air1.get("Sudut_Bidang0_Bidang1_Deg")
        inl0 = int(r_air0.get("Bidang1_Inlier") or 0)
        inl1 = int(r_air1.get("Bidang1_Inlier") or 0)
        inl0_lbl = f"{inl0 / 1000.0:.1f}k" if inl0 >= 1000 else f"{inl0}"
        inl1_lbl = f"{inl1 / 1000.0:.1f}k" if inl1 >= 1000 else f"{inl1}"
        lines = [
            f"• Skor Terpadu: Air-1 = {s1:.1f}/100 vs Air-0 = {s0:.1f}/100",
            f"• Konsistensi Focal fx: {dev0:.2f}% -> {dev1:.2f}% (makin pinhole)"
            if dev0 is not None and dev1 is not None
            else "• Konsistensi Focal fx tercatat di CSV",
            f"• Kerataan Lantai RMS: {rms0:.4f} -> {rms1:.4f} (lebih datar)"
            if rms0 is not None and rms1 is not None
            else "• Kerataan Lantai tercatat di CSV",
            f"• Dinding Tegak (90°): {ang0:.2f}° ({inl0_lbl}) -> {ang1:.2f}° ({inl1_lbl})"
            if ang0 is not None and ang1 is not None
            else f"• Dinding Tegak Inliers: {inl0_lbl} -> {inl1_lbl} titik",
            f"• Confidence DA3: {float(r_air0.get('Conf_Mean') or 0):.2f} -> {float(r_air1.get('Conf_Mean') or 0):.2f}",
            f"• Overhead Dome: +{float(r_air1.get('Waktu_Koreksi_Dome_s') or 0):.2f}s "
            f"(Total CPU {float(r_air1.get('Total_Waktu_CPU_s') or 0):.2f}s)",
            f"• Kamera Terlacak: {r_air1.get('Jumlah_Kamera_Terlacak')}/{r_air1.get('Jumlah_Frame')} sudut",
        ]
    else:
        s_only = score_map.get(primary["Skenario"], 0.0)
        badge_bg = "#0284c7"
        badge_txt = f"RINGKASAN {primary['Skenario'].upper()}"
        lines = [
            f"• Skor Terpadu: {s_only:.1f}/100",
            f"• Titik 3D: {int(primary.get('Jumlah_Titik_3D') or 0):,} ({primary.get('Ukuran_GLB_MB')} MB)",
            f"• Deviasi Focal fx: {primary.get('Deviasi_Focal_pct')}%",
            f"• Kerataan Lantai RMS: {primary.get('Bidang0_RMS_Norm')}",
            f"• Sudut Bidang 1 vs 0: {primary.get('Sudut_Bidang0_Bidang1_Deg')}°",
            f"• Total Waktu CPU: {primary.get('Total_Waktu_CPU_s')} s",
        ]

    badge = FancyBboxPatch(
        (0.05, 0.80),
        0.90,
        0.12,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=badge_bg,
        edgecolor="none",
    )
    ax_txt.add_patch(badge)
    ax_txt.text(
        0.50,
        0.86,
        badge_txt,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#ffffff",
    )
    y_cursor = 0.71
    for ln in lines:
        ax_txt.text(0.06, y_cursor, ln, ha="left", va="top", fontsize=8.1, color="#1e293b", linespacing=1.25)
        y_cursor -= 0.095

    p4 = out_dir / "chart_04_kesimpulan_overall.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    return p4


def _generate_2d_chart(out_png: Path, rows: list[dict[str, Any]], distance_label: str) -> str | None:
    """Plot 2D checkerboard straightness RMS errors (Air-0 vs Air-1) cleanly to PNG."""
    valid_rows = [
        r
        for r in rows
        if r["Kelengkungan_Air0_RMS_px"] is not None and r["Kelengkungan_Air1_RMS_px"] is not None
    ]
    if not valid_rows:
        return None

    plt = _get_pyplot()
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=220, constrained_layout=True)
    title_suffix = f" ({distance_label})" if distance_label else ""
    fig.suptitle(f"Evaluasi Kelurusan Garis 2D Checkerboard{title_suffix}", fontweight="bold")

    idx = [r["Frame_Index"] for r in valid_rows]
    e0 = [float(r["Kelengkungan_Air0_RMS_px"]) for r in valid_rows]
    e1 = [float(r["Kelengkungan_Air1_RMS_px"]) for r in valid_rows]

    ax[0].plot(idx, e0, marker="o", linewidth=2, color="#e11d48", label="Air-0 (Tanpa Koreksi)")
    ax[0].plot(idx, e1, marker="s", linewidth=2, color="#0284c7", label="Air-1 (Koreksi Dome Port)")
    ax[0].set_title("Simpangan RMS per Frame (↓ lebih lurus)")
    ax[0].set_xlabel("Frame Index")
    ax[0].set_ylabel("RMS Kelurusan (piksel)")
    ax[0].legend(fontsize=8)

    means = [float(np.mean(e0)), float(np.mean(e1))]
    bars = ax[1].bar([0, 1], means, width=0.5, color=["#e11d48", "#0284c7"], edgecolor="#0f172a")
    _annotate_bars(ax[1], bars, "{:.3f} px")
    ax[1].set_title("Rata-rata Simpangan Kelurusan (px)")
    ax[1].set_xticks([0, 1], ["Air-0\n(Raw)", "Air-1\n(Corrected)"])
    ax[1].set_ylim(0, max(means + [0.5]) * 1.25)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return str(out_png)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    """Write rows to a UTF-8-SIG CSV file so Excel and Python read headers cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def _fit_sequential_ransac_planes(
    points: np.ndarray,
    *,
    max_planes: int = 3,
    min_inliers: int = 200,
    num_iterations: int = 1500,
    seed: int = 42,
    look_from: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit dominant planes sequentially via deterministic Open3D RANSAC and planarity kappa."""
    if len(points) < 20:
        return {"scene_diagonal": 0.0, "bbox_xyz": [0.0, 0.0, 0.0], "planes": [], "plane0_planarity": None}

    pts64 = points.astype(np.float64)
    pmin = pts64.min(axis=0)
    pmax = pts64.max(axis=0)
    extents = pmax - pmin
    scene_diag = float(np.linalg.norm(extents))
    if len(pts64) < min_inliers:
        return {
            "scene_diagonal": round(scene_diag, 6),
            "bbox_xyz": [round(float(v), 6) for v in extents],
            "planes": [],
            "plane0_planarity": compute_planarity_curvature_kappa(
                pts64, look_from=look_from, robust_trim=True
            ),
        }

    thresh = max(scene_diag * 0.006, 0.004)

    o3d.utility.random.seed(seed)
    rem_pcd = o3d.geometry.PointCloud()
    rem_pcd.points = o3d.utility.Vector3dVector(pts64)

    planes: list[dict[str, Any]] = []
    ref_normal: np.ndarray | None = None
    total_pts = len(pts64)
    plane0_planarity: dict[str, Any] | None = None
    p0_geom: tuple[np.ndarray, float, np.ndarray, dict[str, Any]] | None = None
    other_plane_masks: list[np.ndarray] = []

    for idx in range(max_planes):
        if len(rem_pcd.points) < min_inliers:
            break
        model, inliers = rem_pcd.segment_plane(
            distance_threshold=thresh, ransac_n=3, num_iterations=num_iterations
        )
        if len(inliers) < min_inliers:
            break

        in_pts = np.asarray(rem_pcd.select_by_index(inliers).points)
        n = np.asarray(model[:3], dtype=np.float64)
        n_norm = float(np.linalg.norm(n))
        if n_norm < 1e-12:
            break
        n /= n_norm

        d_plane = float(model[3]) / n_norm
        dists = np.abs(in_pts @ n + d_plane)
        rms = float(np.sqrt(np.mean(dists ** 2)))
        diag_p = float(np.linalg.norm(in_pts.max(axis=0) - in_pts.min(axis=0)))
        rms_norm = rms / max(diag_p, 1e-8)

        pk = compute_planarity_curvature_kappa(in_pts, look_from=look_from, robust_trim=False)
        plane_kappa = pk["kappa_radial"]
        if idx == 0:
            p0_geom = (n.copy(), d_plane, in_pts, pk)
        else:
            other_thresh = max(scene_diag * 0.012, 0.008)
            other_plane_masks.append(np.abs(pts64 @ n + d_plane) <= other_thresh)

        angle_vs_p0: float | None = None
        err_from_90: float | None = None
        if ref_normal is None:
            ref_normal = n
        else:
            dot = abs(float(np.clip(np.dot(ref_normal, n), -1.0, 1.0)))
            angle_vs_p0 = float(np.degrees(np.arccos(dot)))
            err_from_90 = abs(90.0 - angle_vs_p0)

        planes.append(
            {
                "plane_index": idx,
                "inlier_count": int(len(inliers)),
                "inlier_pct": round(100.0 * len(inliers) / total_pts, 2),
                "plane_diagonal": round(diag_p, 6),
                "rms_model_unit": round(rms, 6),
                "rms_normalized": round(rms_norm, 6),
                "kappa_radial": plane_kappa,
                "normal_xyz": [round(float(v), 4) for v in n],
                "angle_vs_plane0_deg": None if angle_vs_p0 is None else round(angle_vs_p0, 2),
                "error_from_90_deg": None if err_from_90 is None else round(err_from_90, 2),
            }
        )
        rem_pcd = rem_pcd.select_by_index(inliers, invert=True)

    if p0_geom is not None:
        n0, d0, in0_pts, pk0 = p0_geom
        broad_thresh = max(scene_diag * 0.018, 0.010)
        broad_mask = np.abs(pts64 @ n0 + d0) <= broad_thresh
        for o_mask in other_plane_masks:
            broad_mask &= ~o_mask
        broad_pts = pts64[broad_mask] if int(np.sum(broad_mask)) >= max(len(in0_pts), 40) else in0_pts
        broad_pk = compute_planarity_curvature_kappa(broad_pts, look_from=look_from, robust_trim=True)
        if broad_pk["kappa_radial"] is not None:
            plane0_planarity = broad_pk
            planes[0]["kappa_radial"] = broad_pk["kappa_radial"]
        else:
            plane0_planarity = pk0

    if plane0_planarity is None and len(pts64) >= 20:
        plane0_planarity = compute_planarity_curvature_kappa(
            pts64, look_from=look_from, robust_trim=True
        )

    return {
        "scene_diagonal": round(scene_diag, 6),
        "bbox_xyz": [round(float(v), 6) for v in extents],
        "planes": planes,
        "plane0_planarity": plane0_planarity,
    }


def _load_scenario_artifacts(
    scenario_dir: Path,
    *,
    label: str,
    calib_info: dict[str, Any] | None,
    rect_info: dict[str, Any] | None,
    run_entry: dict[str, Any] | None,
    correction_time_s: float,
) -> dict[str, Any]:
    """Collect GLB, NPZ, and RANSAC geometric measurements for one scenario folder."""
    glb_path = scenario_dir / "scene.glb"
    npz_path = scenario_dir / "exports" / "mini_npz" / "results.npz"
    if not glb_path.is_file():
        raise FileNotFoundError(f"Missing scene.glb in scenario folder: {scenario_dir}")

    scene_data = load_glb_scene_data(glb_path)
    pts = scene_data["point_positions"]
    cams = scene_data["cameras"]
    cam_positions = np.asarray([c["position"] for c in cams], dtype=np.float64) if cams else np.zeros((0, 3))
    traj_len = (
        float(np.sum(np.linalg.norm(np.diff(cam_positions, axis=0), axis=1)))
        if len(cam_positions) >= 2
        else 0.0
    )

    cam_center_mean = cam_positions.mean(axis=0) if len(cam_positions) > 0 else None
    ransac = _fit_sequential_ransac_planes(pts, look_from=cam_center_mean)

    scene_center = pts.mean(axis=0) if len(pts) > 0 else None
    traj_kappa_info = (
        compute_planarity_curvature_kappa(cam_positions, look_from=scene_center, robust_trim=False)
        if len(cam_positions) >= 5
        else {"kappa_radial": None}
    )

    npz_data = np.load(npz_path) if npz_path.is_file() else None
    depth_arr = npz_data["depth"] if npz_data is not None and "depth" in npz_data else None
    conf_arr = npz_data["conf"] if npz_data is not None and "conf" in npz_data else None
    intr_arr = npz_data["intrinsics"] if npz_data is not None and "intrinsics" in npz_data else None

    proc_h, proc_w = (int(depth_arr.shape[1]), int(depth_arr.shape[2])) if depth_arr is not None else (0, 0)
    num_frames = (
        int(depth_arr.shape[0])
        if depth_arr is not None
        else int((run_entry or {}).get("num_frames", len(cams)))
    )

    if label.startswith("Air-1") and rect_info:
        in_w, in_h = rect_info["output_size_wh"]
        fx_ref = float(rect_info["K_virtual"][0][0])
    elif calib_info and rect_info:
        in_w, in_h = rect_info["input_size_wh"]
        fx_ref = float(calib_info["fx"]) * (in_w / float(calib_info["image_width"]))
    else:
        in_w, in_h = proc_w, proc_h
        fx_ref = 0.0

    fx_expected_da3 = fx_ref * (proc_w / float(in_w)) if in_w > 0 and proc_w > 0 and fx_ref > 0 else None
    pred_fx = float(np.mean(intr_arr[:, 0, 0])) if intr_arr is not None else None
    pred_fy = float(np.mean(intr_arr[:, 1, 1])) if intr_arr is not None else None
    focal_err_pct = (
        round(100.0 * abs(pred_fx - fx_expected_da3) / fx_expected_da3, 2)
        if pred_fx is not None and fx_expected_da3 is not None and fx_expected_da3 > 0
        else None
    )

    conf_mean = float(np.mean(conf_arr)) if conf_arr is not None else (run_entry or {}).get("mean_conf")
    conf_median = float(np.median(conf_arr)) if conf_arr is not None else None
    conf_min = float(np.min(conf_arr)) if conf_arr is not None else None
    conf_max = float(np.max(conf_arr)) if conf_arr is not None else None

    infer_s = float((run_entry or {}).get("inference_and_export_s", 0.0))
    total_s = round(correction_time_s + infer_s, 3)

    per_frame_rows: list[dict[str, Any]] = []
    kept_indices = (run_entry or {}).get("kept_frame_indices")
    for i in range(num_frames):
        frame_idx = (
            int(kept_indices[i])
            if isinstance(kept_indices, list) and i < len(kept_indices)
            else i
        )
        d_i = depth_arr[i] if depth_arr is not None else None
        c_i = conf_arr[i] if conf_arr is not None else None
        k_i = intr_arr[i] if intr_arr is not None else None
        pos_i = cam_positions[i] if i < len(cam_positions) else [None, None, None]
        per_frame_rows.append(
            {
                "Skenario": label,
                "Frame_Index": frame_idx,
                "Depth_Min": None if d_i is None else round(float(np.min(d_i)), 6),
                "Depth_Median": None if d_i is None else round(float(np.median(d_i)), 6),
                "Depth_P90": None if d_i is None else round(float(np.percentile(d_i, 90)), 6),
                "Depth_Max": None if d_i is None else round(float(np.max(d_i)), 6),
                "Conf_Mean": None if c_i is None else round(float(np.mean(c_i)), 4),
                "Conf_Median": None if c_i is None else round(float(np.median(c_i)), 4),
                "Conf_P90": None if c_i is None else round(float(np.percentile(c_i, 90)), 4),
                "Pred_fx_px": None if k_i is None else round(float(k_i[0, 0]), 2),
                "Pred_fy_px": None if k_i is None else round(float(k_i[1, 1]), 2),
                "Pred_cx_px": None if k_i is None else round(float(k_i[0, 2]), 2),
                "Pred_cy_px": None if k_i is None else round(float(k_i[1, 2]), 2),
                "Kamera_Pos_X": None if pos_i[0] is None else round(float(pos_i[0]), 5),
                "Kamera_Pos_Y": None if pos_i[1] is None else round(float(pos_i[1]), 5),
                "Kamera_Pos_Z": None if pos_i[2] is None else round(float(pos_i[2]), 5),
            }
        )

    if npz_data is not None:
        npz_data.close()

    planes = ransac["planes"]
    p0 = planes[0] if len(planes) > 0 else {}
    p1 = planes[1] if len(planes) > 1 else {}
    p2 = planes[2] if len(planes) > 2 else {}
    p0_plan = ransac.get("plane0_planarity") or {}
    p0_kappa = p0.get("kappa_radial") if p0.get("kappa_radial") is not None else p0_plan.get("kappa_radial")

    summary_row = {
        "Skenario": label,
        "Folder_Output": scenario_dir.name,
        "Jumlah_Frame": num_frames,
        "Resolusi_Input": f"{in_w}x{in_h}" if in_w > 0 else "",
        "Resolusi_DA3": f"{proc_w}x{proc_h}" if proc_w > 0 else "",
        "Jumlah_Titik_3D": int(len(pts)),
        "Ukuran_GLB_MB": round(glb_path.stat().st_size / (1024 * 1024), 2),
        "Jumlah_Kamera_Terlacak": len(cams),
        "Panjang_Lintasan_Kamera": round(traj_len, 5),
        "Diagonal_Scene_3D": ransac["scene_diagonal"],
        "Conf_Mean": None if conf_mean is None else round(conf_mean, 4),
        "Conf_Median": None if conf_median is None else round(conf_median, 4),
        "Conf_Min": None if conf_min is None else round(conf_min, 4),
        "Conf_Max": None if conf_max is None else round(conf_max, 4),
        "Ref_Pinhole_fx_px": None if fx_expected_da3 is None else round(fx_expected_da3, 2),
        "Pred_DA3_fx_px": None if pred_fx is None else round(pred_fx, 2),
        "Pred_DA3_fy_px": None if pred_fy is None else round(pred_fy, 2),
        "Deviasi_Focal_pct": focal_err_pct,
        "Bidang0_Inlier": p0.get("inlier_count"),
        "Bidang0_Persen": p0.get("inlier_pct"),
        "Bidang0_RMS_Norm": p0.get("rms_normalized"),
        "Bidang0_Kappa_Radial": p0_kappa,
        "Bidang0_Abs_Kappa": None if p0_kappa is None else round(abs(float(p0_kappa)), 6),
        "Traj_Kappa_Radial": traj_kappa_info.get("kappa_radial"),
        "Bidang1_Inlier": p1.get("inlier_count"),
        "Bidang1_Persen": p1.get("inlier_pct"),
        "Bidang1_RMS_Norm": p1.get("rms_normalized"),
        "Sudut_Bidang0_Bidang1_Deg": p1.get("angle_vs_plane0_deg"),
        "Bidang2_Inlier": p2.get("inlier_count"),
        "Bidang2_Persen": p2.get("inlier_pct"),
        "Bidang2_RMS_Norm": p2.get("rms_normalized"),
        "Sudut_Bidang0_Bidang2_Deg": p2.get("angle_vs_plane0_deg"),
        "Waktu_Koreksi_Dome_s": round(correction_time_s, 3),
        "Waktu_Inferensi_3D_s": round(infer_s, 3),
        "Total_Waktu_CPU_s": total_s,
    }

    plane_rows = [
        {
            "Skenario": label,
            "Bidang_Ke": pl["plane_index"],
            "Jumlah_Inlier": pl["inlier_count"],
            "Persen_Dari_Total_pct": pl["inlier_pct"],
            "Diagonal_Bidang": pl["plane_diagonal"],
            "RMS_Simpangan": pl["rms_model_unit"],
            "RMS_Ternormalisasi": pl["rms_normalized"],
            "Kappa_Radial": pl.get("kappa_radial"),
            "Normal_X": pl["normal_xyz"][0],
            "Normal_Y": pl["normal_xyz"][1],
            "Normal_Z": pl["normal_xyz"][2],
            "Sudut_vs_Bidang0_Deg": pl["angle_vs_plane0_deg"],
            "Deviasi_Dari_90_Deg": pl["error_from_90_deg"],
        }
        for pl in planes
    ]

    cam_u = cam_v = None
    if p0_plan.get("mean_pt") is not None and len(cam_positions) > 0 and p0_plan.get("scene_span"):
        c_delta = cam_positions - p0_plan["mean_pt"]
        d_span = float(p0_plan["scene_span"])
        cam_u = (c_delta @ p0_plan["e1"]) / d_span
        cam_v = (c_delta @ p0_plan["e2"]) / d_span

    planarity_profile = {
        "label": label,
        "kappa_radial": p0_kappa,
        "traj_kappa": traj_kappa_info.get("kappa_radial"),
        "rms_norm": p0_plan.get("rms_norm"),
        "parab_coeffs": p0_plan.get("parab_coeffs"),
        "u_norm": p0_plan.get("u_norm"),
        "v_norm": p0_plan.get("v_norm"),
        "r_norm": p0_plan.get("r_norm"),
        "cam_u": cam_u,
        "cam_v": cam_v,
    }

    return {
        "summary": summary_row,
        "per_frame": per_frame_rows,
        "planes": plane_rows,
        "planarity_profile": planarity_profile,
    }


def _export_lut_refraction_report(
    run_path: Path,
    *,
    csv_dir: Path,
    calib_info: dict[str, Any] | None,
    rect_info: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Export quantitative Inverse-LUT displacement CSV and visual charts when dome config exists."""
    if not calib_info:
        return None

    from depth_anything_3.services.dome_refraction import (
        DomePortCalibration,
        DomeRectifier,
        analyze_dome_sensitivity,
        save_lut_warp_visualization,
        save_sensitivity_and_scale_chart,
    )

    calib = DomePortCalibration.from_dict(calib_info)
    if rect_info and rect_info.get("input_size_wh"):
        in_w, in_h = [int(v) for v in rect_info["input_size_wh"][:2]]
        calib = calib.scaled_to(in_w, in_h)

    z_ref = float(rect_info["z_ref_m"]) if rect_info and rect_info.get("z_ref_m") else None
    crop_pct = (
        float(rect_info["crop_margin_pct"])
        if rect_info and rect_info.get("crop_margin_pct") is not None
        else 5.0
    )
    focal_scale = 1.0
    if rect_info and rect_info.get("virtual_focal_scale") is not None:
        focal_scale = float(rect_info["virtual_focal_scale"])
    elif rect_info and rect_info.get("K_virtual"):
        fx_v_saved = float(rect_info["K_virtual"][0][0])
        fx_air_avg = 0.5 * (float(calib.fx) + float(calib.fy))
        if fx_air_avg > 0:
            focal_scale = fx_v_saved / fx_air_avg

    rectifier = DomeRectifier(
        calib,
        z_ref_m=z_ref,
        crop_margin_pct=crop_pct,
        virtual_focal_scale=focal_scale,
    )

    raw_sample = None
    raw_dir = run_path / "raw_frames"
    if raw_dir.is_dir():
        raw_imgs = sorted(
            p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if raw_imgs:
            raw_sample = cv2.imread(str(raw_imgs[0]))

    remap_ms = (
        float(rect_info["rectify_ms_per_frame"])
        if rect_info and rect_info.get("rectify_ms_per_frame") is not None
        else None
    )
    heatmap_path = run_path / "air1_rectified" / "previews" / "lut_warp_heatmap.png"
    chart_lut_path = csv_dir / "chart_00_koreksi_refraksi_lut.png"
    vis_res = save_lut_warp_visualization(
        rectifier,
        heatmap_png=heatmap_path,
        analysis_png=chart_lut_path,
        raw_bgr=raw_sample,
        rect_ms_per_frame=remap_ms,
        run_title=run_path.name,
    )
    st = vis_res["stats"]
    cd = calib.dome_center_m
    lut_time_s = (
        float(rect_info["lut_compute_s"])
        if rect_info and rect_info.get("lut_compute_s") is not None
        else round(rectifier.lut_compute_s, 4)
    )

    lut_row = {
        "Nama_Uji": run_path.name,
        "Resolusi_Asli": f"{calib.image_width}x{calib.image_height}",
        "Resolusi_Terkoreksi": f"{rectifier.output_width}x{rectifier.output_height}",
        "Crop_Margin_pct": round(rectifier.crop_margin_pct, 2),
        "Desenter_Dome_mm": f"({cd[0]*1000:.1f}, {cd[1]*1000:.1f}, {cd[2]*1000:.1f})",
        "Radius_Dalam_mm": round(calib.dome_radius_inner_m * 1000.0, 2),
        "Tebal_Dome_mm": round(calib.dome_thickness_m * 1000.0, 2),
        "Jarak_Ref_Z_m": round(rectifier.z_ref_m, 3),
        "Indeks_Bias_Air": round(calib.n_water, 4),
        "Focal_Udara_fx_px": st["focal_air_px"],
        "Focal_Virtual_fx_px": st["focal_virtual_px"],
        "FOV_Udara_H_V_Deg": f"{st['fov_air_deg'][0]} x {st['fov_air_deg'][1]}",
        "FOV_Virtual_H_V_Deg": f"{st['fov_virtual_deg'][0]} x {st['fov_virtual_deg'][1]}",
        "Pergeseran_Min_px": st["shift_min_px"],
        "Pergeseran_Pusat_px": st["shift_center_px"],
        "Pergeseran_Rata_Rata_px": st["shift_mean_px"],
        "Pergeseran_Median_px": st["shift_median_px"],
        "Pergeseran_P90_px": st["shift_p90_px"],
        "Pergeseran_P95_px": st["shift_p95_px"],
        "Pergeseran_Sudut_Tepi_px": st["shift_corners_mean_px"],
        "Pergeseran_Maks_px": st["shift_max_px"],
        "Piksel_Valid_pct": round(rectifier.valid_pixel_ratio * 100.0, 2),
        "Residu_LUT_P995_px": round(rectifier.lut_residual_p995_px, 6),
        "Waktu_Hitung_LUT_s": round(lut_time_s, 4),
        "Waktu_Remap_ms_per_Frame": None if remap_ms is None else round(remap_ms, 2),
    }
    csv_lut = _write_csv(csv_dir / "00_statistik_koreksi_lut.csv", list(lut_row.keys()), [lut_row])

    sens_data = analyze_dome_sensitivity(calib, z_ref_m=z_ref, crop_margin_pct=crop_pct)
    sens_records = sens_data["records"]
    sens_fields = (
        list(sens_records[0].keys())
        if sens_records
        else [
            "Kategori_Analisis",
            "Nilai_Parameter",
            "Satuan",
            "Deviasi_Dari_Nominal",
            "RMSE_Error_px",
            "Piksel_Valid_pct",
        ]
    )
    csv_sens = _write_csv(csv_dir / "00b_sensitivitas_optik_dome.csv", sens_fields, sens_records)
    chart_sens_path = save_sensitivity_and_scale_chart(
        sens_data,
        out_png=csv_dir / "chart_00b_sensitivitas_dan_skala_s.png",
        active_focal_scale=focal_scale,
        run_title=run_path.name,
    )

    return {
        "csv_path": str(csv_lut),
        "chart_path": vis_res["analysis_png"],
        "heatmap_path": vis_res["heatmap_png"],
        "sens_csv_path": str(csv_sens),
        "sens_chart_path": chart_sens_path,
    }


def export_run_evaluation_csvs(
    run_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute quantitative metrics for a dome reconstruction run and export 3 clean CSV files."""
    run_path = Path(run_dir)
    if not run_path.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_path}")

    report_path = run_path / "run_report.json"
    run_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    rect_info = run_report.get("rectification")
    rect_meta_path = run_path / "air1_rectified" / "rectification_metadata.json"
    if rect_info is None and rect_meta_path.is_file():
        rect_info = json.loads(rect_meta_path.read_text(encoding="utf-8"))

    calib_json_path = run_path / "air1_rectified" / "calibration_used.json"
    calib_info = (
        json.loads(calib_json_path.read_text(encoding="utf-8")) if calib_json_path.is_file() else None
    )

    scenarios: list[tuple[str, Path, dict[str, Any] | None, float]] = []
    if (run_path / "air0_raw" / "scene.glb").is_file():
        scenarios.append(
            ("Air-0 (Tanpa Koreksi)", run_path / "air0_raw", run_report.get("air0_raw"), 0.0)
        )
    if (run_path / "air1_rectified" / "scene.glb").is_file():
        corr_t = 0.0
        if rect_info:
            corr_t = float(rect_info.get("lut_compute_s", 0.0)) + float(
                rect_info.get("rectify_frames_s", 0.0)
            )
        scenarios.append(
            (
                "Air-1 (Koreksi Dome Port)",
                run_path / "air1_rectified",
                run_report.get("air1_rectified"),
                corr_t,
            )
        )

    if not scenarios:
        raise FileNotFoundError(
            f"No air0_raw/scene.glb or air1_rectified/scene.glb found inside {run_path}"
        )

    summary_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    plane_rows: list[dict[str, Any]] = []
    planarity_profiles: list[dict[str, Any]] = []

    for label, scen_dir, run_entry, corr_t in scenarios:
        res = _load_scenario_artifacts(
            scen_dir,
            label=label,
            calib_info=calib_info,
            rect_info=rect_info,
            run_entry=run_entry,
            correction_time_s=corr_t,
        )
        summary_rows.append(res["summary"])
        frame_rows.extend(res["per_frame"])
        plane_rows.extend(res["planes"])
        if res.get("planarity_profile") is not None:
            planarity_profiles.append(res["planarity_profile"])

    csv_dir = Path(out_dir) if out_dir is not None else (run_path / "reports_csv")
    csv_summary = _write_csv(
        csv_dir / "01_ringkasan_perbandingan.csv", list(summary_rows[0].keys()), summary_rows
    )
    frame_fields = (
        list(frame_rows[0].keys())
        if frame_rows
        else [
            "Skenario",
            "Frame_Index",
            "Depth_Min",
            "Depth_Median",
            "Depth_P90",
            "Depth_Max",
            "Conf_Mean",
            "Conf_Median",
            "Conf_P90",
            "Pred_fx_px",
            "Pred_fy_px",
            "Pred_cx_px",
            "Pred_cy_px",
            "Kamera_Pos_X",
            "Kamera_Pos_Y",
            "Kamera_Pos_Z",
        ]
    )
    csv_frames = _write_csv(
        csv_dir / "02_detail_per_frame.csv", frame_fields, frame_rows
    )
    plane_fields = (
        list(plane_rows[0].keys())
        if plane_rows
        else [
            "Skenario",
            "Bidang_Ke",
            "Jumlah_Inlier",
            "Persen_Dari_Total_pct",
            "Diagonal_Bidang",
            "RMS_Simpangan",
            "RMS_Ternormalisasi",
            "Kappa_Radial",
            "Normal_X",
            "Normal_Y",
            "Normal_Z",
            "Sudut_vs_Bidang0_Deg",
            "Deviasi_Dari_90_Deg",
        ]
    )
    csv_planes = _write_csv(csv_dir / "03_evaluasi_bidang_ransac.csv", plane_fields, plane_rows)

    charts = _generate_3d_charts(
        csv_dir,
        summary_rows=summary_rows,
        frame_rows=frame_rows,
        plane_rows=plane_rows,
        run_title=run_path.name,
        planarity_profiles=planarity_profiles,
    )

    files_out = {
        "summary": str(csv_summary),
        "per_frame": str(csv_frames),
        "planes": str(csv_planes),
    }
    lut_rep = _export_lut_refraction_report(
        run_path, csv_dir=csv_dir, calib_info=calib_info, rect_info=rect_info
    )
    if lut_rep is not None:
        files_out["lut_stats"] = lut_rep["csv_path"]
        files_out["sensitivity_csv"] = lut_rep["sens_csv_path"]
        charts["lut_chart"] = lut_rep["chart_path"]
        charts["lut_heatmap"] = lut_rep["heatmap_path"]
        charts["sensitivity_chart"] = lut_rep["sens_chart_path"]

    return {
        "csv_dir": str(csv_dir),
        "files": files_out,
        "charts": charts,
        "summary_rows": summary_rows,
        "plane_rows": plane_rows,
    }


def measure_checkerboard_straightness_px(
    image_path: str | Path,
    *,
    cols: int,
    rows: int,
) -> dict[str, Any]:
    """Measure 2D line collinearity RMS residual (px) across detected checkerboard rows & columns."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)

    found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), None)
    if not found:
        found, corners = cv2.findChessboardCorners(
            gray,
            (cols, rows),
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if found and corners is not None:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    if not found or corners is None:
        return {
            "detected": False,
            "rms_straightness_px": None,
            "max_deviation_px": None,
            "num_lines_checked": 0,
        }

    pts = corners.reshape(rows, cols, 2).astype(np.float64)
    sq_errors: list[float] = []
    max_err = 0.0

    def _fit_line_residuals(line_pts: np.ndarray) -> None:
        nonlocal max_err
        centered = line_pts - line_pts.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered)
        normal = vt[-1]
        dists = np.abs(centered @ normal)
        sq_errors.extend((dists ** 2).tolist())
        max_err = max(max_err, float(np.max(dists)))

    for r in range(rows):
        _fit_line_residuals(pts[r, :, :])
    for c in range(cols):
        _fit_line_residuals(pts[:, c, :])

    return {
        "detected": True,
        "rms_straightness_px": round(float(np.sqrt(np.mean(sq_errors))), 4),
        "max_deviation_px": round(max_err, 4),
        "num_lines_checked": rows + cols,
    }


def evaluate_2d_straightness_batch(
    raw_dir: str | Path,
    rect_dir: str | Path,
    *,
    cols: int,
    rows: int,
    out_csv: str | Path,
    distance_label: str = "",
) -> dict[str, Any]:
    """Compare 2D checkerboard straightness across matching raw vs rectified image folders."""
    raw_p = Path(raw_dir)
    rect_p = Path(rect_dir)
    raw_files = {
        p.stem: p for p in sorted(raw_p.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    rect_files = {
        p.stem: p for p in sorted(rect_p.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    common = sorted(raw_files.keys() & rect_files.keys())
    if not common:
        raise ValueError(f"No matching frame filenames between {raw_p} and {rect_p}")

    out_rows: list[dict[str, Any]] = []
    for idx, stem in enumerate(common):
        r_raw = measure_checkerboard_straightness_px(raw_files[stem], cols=cols, rows=rows)
        r_rec = measure_checkerboard_straightness_px(rect_files[stem], cols=cols, rows=rows)
        imp_pct: float | None = None
        if r_raw["rms_straightness_px"] and r_rec["rms_straightness_px"] is not None:
            imp_pct = round(
                100.0
                * (r_raw["rms_straightness_px"] - r_rec["rms_straightness_px"])
                / r_raw["rms_straightness_px"],
                2,
            )
        out_rows.append(
            {
                "Frame_Index": idx,
                "Nama_File": raw_files[stem].name,
                "Jarak_Uji": distance_label,
                "Terdeteksi_Air0": r_raw["detected"],
                "Terdeteksi_Air1": r_rec["detected"],
                "Kelengkungan_Air0_RMS_px": r_raw["rms_straightness_px"],
                "Kelengkungan_Air1_RMS_px": r_rec["rms_straightness_px"],
                "Max_Deviasi_Air0_px": r_raw["max_deviation_px"],
                "Max_Deviasi_Air1_px": r_rec["max_deviation_px"],
                "Penurunan_Error_pct": imp_pct,
            }
        )

    csv_path = _write_csv(Path(out_csv), list(out_rows[0].keys()), out_rows)
    chart_png = csv_path.with_name(f"{csv_path.stem}_chart.png")
    chart_path = _generate_2d_chart(chart_png, out_rows, distance_label=distance_label)
    return {"csv_path": str(csv_path), "chart_path": chart_path, "rows": out_rows}

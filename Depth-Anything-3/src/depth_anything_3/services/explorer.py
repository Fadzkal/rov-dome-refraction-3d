# Copyright (c) 2026 Fadzkal Luthfi
#
# Licensed under the Apache License, Version 2.0 (see Depth-Anything-3/LICENSE).
"""Custom WebGL2 3D Explorer server with white background and WASD + 360° game-like controls."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import threading
from typing import Any
import webbrowser

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
import uvicorn

from depth_anything_3.services.live_cam import load_glb_scene_data

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def discover_scans(target: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Discover all scene.glb scans under target (single file, scan folder, or workspace tree)."""
    resolved = target.resolve()
    if resolved.is_file():
        if resolved.suffix.lower() != ".glb":
            raise ValueError(f"Expected a .glb file, got: {resolved}")
        scan_dir = resolved.parent
        return scan_dir, [_build_scan_entry(resolved, scan_dir, scan_dir.name)]

    if not resolved.is_dir():
        raise FileNotFoundError(f"Path not found: {resolved}")

    glb_files = sorted(
        resolved.glob("**/scene.glb"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not glb_files:
        glb_files = sorted(
            resolved.glob("**/*.glb"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    scans: list[dict[str, Any]] = []
    for glb_path in glb_files:
        rel = glb_path.parent.relative_to(resolved)
        scan_id = "." if str(rel) == "." else rel.as_posix()
        label = glb_path.parent.name if scan_id == "." else scan_id
        scans.append(_build_scan_entry(glb_path, resolved, label, scan_id=scan_id))

    return resolved, scans


def _build_scan_entry(
    glb_path: Path, root: Path, label: str, scan_id: str | None = None
) -> dict[str, Any]:
    scan_dir = glb_path.parent
    depth_dir = scan_dir / "depth_vis"
    depth_files: list[str] = []
    if depth_dir.is_dir():
        depth_files = sorted(
            f.name for f in depth_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        )
    return {
        "id": scan_id or glb_path.stem,
        "label": label,
        "glb_path": glb_path,
        "scan_dir": scan_dir,
        "depth_files": depth_files,
        "size_mb": round(glb_path.stat().st_size / (1024 * 1024), 2),
        "root": root,
    }


def _pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + fill * (4 - rem)


def encode_scene_binary(glb_path: Path, scan_meta: dict[str, Any]) -> bytes:
    """Serialize point cloud, camera frustums, and metadata into a 4-byte aligned binary payload."""
    data = load_glb_scene_data(glb_path)
    pts = data["point_positions"]
    p_cols = data["point_colors"]
    lines = data["line_positions"]
    l_cols = data["line_colors"]

    header = {
        "scanId": scan_meta["id"],
        "label": scan_meta["label"],
        "pointCount": int(len(pts)),
        "lineVertexCount": int(len(lines)),
        "center": data["center"],
        "radius": data["radius"],
        "yMin": data["y_min"],
        "cameras": data["cameras"],
        "depthFiles": scan_meta["depth_files"],
    }
    # Pad JSON header with ASCII spaces (valid JSON whitespace) for 4-byte alignment.
    header_bytes = _pad4(json.dumps(header, separators=(",", ":")).encode("utf-8"), fill=b" ")
    pts_bytes = pts.tobytes()
    p_cols_bytes = _pad4(p_cols.tobytes())
    lines_bytes = lines.tobytes()
    l_cols_bytes = _pad4(l_cols.tobytes())

    return b"".join(
        [
            struct.pack("<I", len(header_bytes)),
            header_bytes,
            pts_bytes,
            p_cols_bytes,
            lines_bytes,
            l_cols_bytes,
        ]
    )


EXPLORER_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ROV Dome — 3D Scene Explorer</title>
  <style>
    :root {
      --bg: #ffffff;
      --panel: rgba(255, 255, 255, 0.90);
      --border: rgba(15, 23, 42, 0.12);
      --text: #0f172a;
      --muted: #475569;
      --accent: #0284c7;
      --accent-soft: rgba(2, 132, 199, 0.12);
      --shadow: 0 10px 28px rgba(15, 23, 42, 0.10);
    }
    * { box-sizing: border-box; user-select: none; }
    html, body {
      margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
      background: var(--bg); color: var(--text);
      font: 13px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    }
    #glcanvas {
      position: fixed; inset: 0; width: 100%; height: 100%; display: block;
      background: #ffffff; cursor: grab;
    }
    #glcanvas.dragging { cursor: grabbing; }
    #glcanvas.locked { cursor: none; }

    .hud {
      position: fixed; z-index: 10; transition: opacity 0.18s ease;
    }
    .hud.hidden { opacity: 0; pointer-events: none; }

    .panel {
      background: var(--panel);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border: 1px solid var(--border);
      border-radius: 14px;
      box-shadow: var(--shadow);
    }

    /* Top bar */
    #top-bar {
      top: 14px; left: 14px; right: 14px;
      display: flex; align-items: center; justify-content: space-between;
      gap: 12px; pointer-events: none;
    }
    #top-left, #top-right {
      display: flex; align-items: center; gap: 8px; padding: 8px 12px;
      pointer-events: auto; flex-wrap: wrap;
    }
    .brand { font-weight: 700; font-size: 14px; letter-spacing: -0.01em; display: flex; align-items: center; gap: 7px; }
    .dot { width: 9px; height: 9px; border-radius: 999px; background: var(--accent); display: inline-block; }
    .meta { color: var(--muted); font-size: 12px; padding-left: 4px; }

    select, button {
      font: inherit; color: var(--text); background: #ffffff;
      border: 1px solid var(--border); border-radius: 9px;
      padding: 5px 10px; cursor: pointer; transition: all 0.15s ease;
    }
    select:hover, button:hover { border-color: var(--accent); background: #f8fafc; }
    button.primary {
      background: var(--accent); color: #ffffff; border-color: var(--accent); font-weight: 600;
    }
    button.primary:hover { background: #0369a1; }
    button.active {
      background: var(--accent-soft); color: var(--accent); border-color: var(--accent); font-weight: 600;
    }

    /* Controls panel */
    #settings-panel {
      top: 74px; right: 14px; width: 250px; padding: 12px 14px;
      display: flex; flex-direction: column; gap: 10px;
    }
    .row { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
    .row label { color: var(--muted); font-size: 12px; font-weight: 500; }
    .val { font-variant-numeric: tabular-nums; font-weight: 600; font-size: 12px; min-width: 40px; text-align: right; }
    input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
    .toggle-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 2px; }
    .toggle-grid button { font-size: 11.5px; padding: 6px 8px; }
    #elev-legend {
      display: none; flex-direction: column; gap: 4px; padding-top: 4px;
      border-top: 1px solid var(--border);
    }
    #elev-legend.visible { display: flex; }
    .elev-bar {
      height: 10px; border-radius: 999px; border: 1px solid var(--border);
      background: linear-gradient(90deg, #3d0db8 0%, #0d4df5 20%, #00d1e0 42%, #1aeb38 62%, #ffe00d 82%, #ff240f 100%);
    }
    .elev-labels {
      display: flex; justify-content: space-between; font-size: 10.5px; color: var(--muted); font-weight: 500;
    }

    /* Bottom cameras & controls */
    #bottom-left {
      bottom: 14px; left: 14px; max-width: calc(100vw - 360px);
      padding: 8px 10px; display: flex; align-items: center; gap: 6px; overflow-x: auto;
    }
    .cam-label { color: var(--muted); font-size: 12px; font-weight: 600; white-space: nowrap; margin-right: 2px; }
    .cam-btn {
      font-size: 11.5px; padding: 4px 8px; border-radius: 7px; white-space: nowrap;
      display: inline-flex; align-items: center; gap: 5px;
    }
    .cam-swatch { width: 7px; height: 7px; border-radius: 99px; display: inline-block; }

    #controls-hint {
      bottom: 14px; right: 14px; padding: 10px 13px; max-width: 315px;
      font-size: 11.5px; color: var(--muted); line-height: 1.55;
    }
    #controls-hint b, kbd {
      color: var(--text); font-weight: 600;
    }
    kbd {
      background: #f1f5f9; border: 1px solid var(--border); border-radius: 4px;
      padding: 1px 5px; font-family: ui-monospace, monospace; font-size: 11px;
    }

    /* Crosshair for FPS pointer-lock mode */
    #crosshair {
      position: fixed; left: 50%; top: 50%; width: 10px; height: 10px;
      transform: translate(-50%, -50%); pointer-events: none; z-index: 9; display: none;
    }
    #crosshair::before, #crosshair::after {
      content: ""; position: absolute; background: rgba(15, 23, 42, 0.55);
    }
    #crosshair::before { left: 4px; top: 0; width: 2px; height: 10px; }
    #crosshair::after { top: 4px; left: 0; width: 10px; height: 2px; }

    /* Depth drawer */
    #depth-drawer {
      top: 74px; left: 252px; width: 320px; max-height: calc(100vh - 155px);
      padding: 12px; display: none; flex-direction: column; gap: 10px; overflow-y: auto;
    }
    #depth-drawer.open { display: flex; }
    .depth-item {
      border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: #fff;
      cursor: pointer;
    }
    .depth-item img { width: 100%; display: block; }
    .depth-cap { padding: 4px 8px; font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }

    /* Top-down minimap */
    #minimap-card {
      top: 74px; left: 14px; width: 226px; padding: 10px;
      display: flex; flex-direction: column; gap: 8px;
    }
    #minimap-card.expanded { width: 340px; }
    #minimap-card.collapsed { display: none; }
    .map-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
    .map-title { font-size: 12px; font-weight: 700; display: flex; align-items: center; gap: 5px; }
    .map-actions { display: flex; align-items: center; gap: 4px; }
    .map-actions button { padding: 2px 7px; font-size: 11px; border-radius: 6px; }
    #minimap {
      width: 100%; aspect-ratio: 1 / 1; display: block;
      border: 1px solid var(--border); border-radius: 10px; background: #ffffff;
      cursor: crosshair;
    }
    .map-foot {
      font-size: 10.5px; color: var(--muted); display: flex; justify-content: space-between;
    }

    /* Loading overlay */
    #loading {
      position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
      background: rgba(255, 255, 255, 0.85); z-index: 30; font-size: 15px; font-weight: 600;
      color: var(--text);
    }
    #loading.done { display: none; }

    /* Minimal floating restore button when HUD hidden */
    #hud-restore {
      position: fixed; top: 14px; right: 14px; z-index: 15; display: none;
    }
  </style>
</head>
<body>
  <canvas id="glcanvas"></canvas>
  <div id="crosshair"></div>
  <div id="loading">Loading 3D point cloud...</div>
  <button id="hud-restore" title="Show HUD (H)">Show HUD (H)</button>

  <div id="top-bar" class="hud">
    <div id="top-left" class="panel">
      <div class="brand"><span class="dot"></span>ROV Dome 3D Explorer</div>
      <select id="scan-select"></select>
      <span id="scene-meta" class="meta">0 pts</span>
    </div>
    <div id="top-right" class="panel">
      <button id="btn-top-pov" title="Auto Top-Down Map POV (B)">Top Map POV (B)</button>
      <button id="btn-fps" class="primary" title="Click to lock mouse for 360° game look (ESC to exit)">360° FPS Mode</button>
      <button id="btn-depth" title="Show per-frame depth maps (M)">Depth Maps</button>
      <button id="btn-reset" title="Reset camera (R)">Reset (R)</button>
      <button id="btn-hide" title="Hide UI overlay (H)">Hide UI (H)</button>
    </div>
  </div>

  <div id="minimap-card" class="hud panel">
    <div class="map-head">
      <span class="map-title">Top-Down Map</span>
      <div class="map-actions">
        <button id="btn-map-size" title="Resize minimap">⛶</button>
        <button id="btn-map-hide" title="Hide minimap (N)">✕</button>
      </div>
    </div>
    <canvas id="minimap" width="440" height="440" title="Click on map to teleport"></canvas>
    <div class="map-foot">
      <span>Click map: teleport</span>
      <span id="map-coords">X:0.0 Z:0.0</span>
    </div>
  </div>

  <div id="depth-drawer" class="hud panel">
    <div class="row">
      <b style="font-size:13px;">Per-Frame Depth Maps</b>
      <button id="btn-close-depth" style="padding:2px 8px;">✕</button>
    </div>
    <div id="depth-list" style="display:flex; flex-direction:column; gap:8px;"></div>
  </div>

  <div id="settings-panel" class="hud panel">
    <div>
      <div class="row"><label>Point Size</label><span id="lbl-psize" class="val">2.6</span></div>
      <input id="rng-psize" type="range" min="1" max="8" step="0.2" value="2.6" />
    </div>
    <div>
      <div class="row"><label>Move Speed</label><span id="lbl-speed" class="val">1.0x</span></div>
      <input id="rng-speed" type="range" min="0.1" max="5.0" step="0.1" value="1.0" />
    </div>
    <div>
      <div class="row"><label>Camera FOV (360° Feel)</label><span id="lbl-fov" class="val">70°</span></div>
      <input id="rng-fov" type="range" min="45" max="110" step="1" value="70" />
    </div>
    <div class="toggle-grid">
      <button id="btn-cams" class="active">Cameras (T)</button>
      <button id="btn-grid" class="active">Grid (G)</button>
      <button id="btn-round" class="active">Round Pts</button>
      <button id="btn-map-toggle" class="active">Minimap (N)</button>
      <button id="btn-elev" title="Warna Elevasi Merah-Kuning-Hijau-Biru (V)">Elevation (V)</button>
      <button id="btn-bg">White BG</button>
    </div>
    <div id="elev-legend">
      <div class="row"><label>Skala Ketinggian (Elevasi 3D)</label></div>
      <div class="elev-bar"></div>
      <div class="elev-labels"><span>Rendah (Biru)</span><span>Sedang (Hijau)</span><span>Tinggi (Merah)</span></div>
    </div>
  </div>

  <div id="bottom-left" class="hud panel">
    <span class="cam-label">Tracked Cams:</span>
    <button id="btn-prev-cam" class="cam-btn" title="Previous camera ([)">◀</button>
    <div id="cam-pills" style="display:flex; gap:5px;"></div>
    <button id="btn-next-cam" class="cam-btn" title="Next camera (])">▶</button>
  </div>

  <div id="controls-hint" class="hud panel">
    <div><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> Fly / Pan &nbsp;|&nbsp; <kbd>Space</kbd>/<kbd>E</kbd> Naik &nbsp;|&nbsp; <kbd>C</kbd>/<kbd>Q</kbd> Turun</div>
    <div><kbd>B</kbd> Top POV &nbsp;|&nbsp; <kbd>V</kbd> Elevasi &nbsp;|&nbsp; <kbd>N</kbd> Minimap &nbsp;|&nbsp; <b>Drag</b> / <b>FPS</b> 360°</div>
    <div><kbd>Shift</kbd> Sprint &nbsp;|&nbsp; <kbd>Scroll</kbd> Speed &nbsp;|&nbsp; <kbd>[</kbd><kbd>]</kbd> Kamera &nbsp;|&nbsp; <kbd>H</kbd> Hide HUD</div>
  </div>

  <script>
  (() => {
    const canvas = document.getElementById("glcanvas");
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
    if (!gl) {
      document.getElementById("loading").textContent = "WebGL2 tidak didukung di browser ini.";
      return;
    }

    // --- Shaders ---
    const PT_VS = `#version 300 es
      precision highp float;
      layout(location = 0) in vec3 aPos;
      layout(location = 1) in vec3 aCol;
      uniform mat4 uMVP;
      uniform float uPointSize;
      uniform int uColorMode;
      uniform float uElevMin;
      uniform float uElevMax;
      out vec3 vCol;
      vec3 jetBathymetry(float t) {
        t = clamp(t, 0.0, 1.0);
        vec3 c0 = vec3(0.24, 0.05, 0.72);
        vec3 c1 = vec3(0.05, 0.30, 0.96);
        vec3 c2 = vec3(0.00, 0.82, 0.88);
        vec3 c3 = vec3(0.10, 0.92, 0.22);
        vec3 c4 = vec3(1.00, 0.88, 0.05);
        vec3 c5 = vec3(1.00, 0.14, 0.06);
        if (t < 0.20) return mix(c0, c1, t / 0.20);
        if (t < 0.42) return mix(c1, c2, (t - 0.20) / 0.22);
        if (t < 0.62) return mix(c2, c3, (t - 0.42) / 0.20);
        if (t < 0.82) return mix(c3, c4, (t - 0.62) / 0.20);
        return mix(c4, c5, (t - 0.82) / 0.18);
      }
      void main() {
        gl_Position = uMVP * vec4(aPos, 1.0);
        gl_PointSize = uPointSize;
        if (uColorMode == 1) {
          float span = max(uElevMax - uElevMin, 1e-4);
          float t = clamp((aPos.y - uElevMin) / span, 0.0, 1.0);
          float luma = dot(aCol, vec3(0.299, 0.587, 0.114));
          float shade = clamp(0.70 + 0.34 * luma, 0.62, 1.05);
          vCol = clamp(jetBathymetry(t) * shade, 0.0, 1.0);
        } else {
          vCol = aCol;
        }
      }
    `;
    const PT_FS = `#version 300 es
      precision mediump float;
      in vec3 vCol;
      uniform int uRound;
      out vec4 outCol;
      void main() {
        if (uRound == 1) {
          vec2 d = gl_PointCoord - vec2(0.5);
          if (dot(d, d) > 0.25) discard;
        }
        outCol = vec4(vCol, 1.0);
      }
    `;
    const LINE_VS = `#version 300 es
      precision highp float;
      layout(location = 0) in vec3 aPos;
      layout(location = 1) in vec3 aCol;
      uniform mat4 uMVP;
      out vec3 vCol;
      void main() {
        gl_Position = uMVP * vec4(aPos, 1.0);
        vCol = aCol;
      }
    `;
    const LINE_FS = `#version 300 es
      precision mediump float;
      in vec3 vCol;
      out vec4 outCol;
      void main() { outCol = vec4(vCol, 1.0); }
    `;

    function compile(type, src) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    function link(vsSrc, fsSrc) {
      const p = gl.createProgram();
      gl.attachShader(p, compile(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fsSrc));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return p;
    }

    const ptProg = link(PT_VS, PT_FS);
    const lineProg = link(LINE_VS, LINE_FS);

    // --- Math helpers (column-major 4x4) ---
    function perspective(fovDeg, aspect, near, far) {
      const f = 1.0 / Math.tan((fovDeg * Math.PI) / 360.0);
      const nf = 1.0 / (near - far);
      return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) * nf, -1,
        0, 0, 2 * far * near * nf, 0,
      ]);
    }
    function multiplyMat4(a, b) {
      const out = new Float32Array(16);
      for (let c = 0; c < 4; c++) {
        for (let r = 0; r < 4; r++) {
          out[c * 4 + r] =
            a[0 * 4 + r] * b[c * 4 + 0] +
            a[1 * 4 + r] * b[c * 4 + 1] +
            a[2 * 4 + r] * b[c * 4 + 2] +
            a[3 * 4 + r] * b[c * 4 + 3];
        }
      }
      return out;
    }
    function norm3(v) {
      const l = Math.hypot(v[0], v[1], v[2]) || 1.0;
      return [v[0] / l, v[1] / l, v[2] / l];
    }
    function cross3(a, b) {
      return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
    }
    function buildViewMatrix(pos, yaw, pitch) {
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const fwd = [sy * cp, sp, -cy * cp];
      const right = norm3(cross3(fwd, [0, 1, 0]));
      const up = cross3(right, fwd);
      const m = new Float32Array([
        right[0], up[0], -fwd[0], 0,
        right[1], up[1], -fwd[1], 0,
        right[2], up[2], -fwd[2], 0,
        -(right[0]*pos[0] + right[1]*pos[1] + right[2]*pos[2]),
        -(up[0]*pos[0] + up[1]*pos[1] + up[2]*pos[2]),
        fwd[0]*pos[0] + fwd[1]*pos[1] + fwd[2]*pos[2],
        1,
      ]);
      return { mat: m, fwd, right, up };
    }
    function yawPitchFromDir(dir) {
      const d = norm3(dir);
      const pitch = Math.asin(Math.max(-0.999, Math.min(0.999, d[1])));
      const yaw = Math.atan2(d[0], -d[2]);
      return { yaw, pitch };
    }

    // --- State ---
    const state = {
      scans: [],
      pointCount: 0,
      lineCount: 0,
      gridCount: 0,
      center: [0, 0, 0],
      radius: 1.0,
      yMin: -0.5,
      cameras: [],
      activeCamIdx: 0,
      pos: [0, 0, 1.5],
      yaw: 0,
      pitch: 0,
      glide: null,
      pointSize: 2.6,
      speedMult: 1.0,
      fov: 70,
      showCams: true,
      showGrid: true,
      roundPts: true,
      whiteBg: true,
      colorMode: 0,
      showMinimap: true,
      topDownMode: false,
      saved3dPose: null,
      mapBounds: { minX: -1, maxX: 1, minZ: -1, maxZ: 1, minY: -0.5, maxY: 0.5 },
      minimapBase: null,
      hudHidden: false,
      keys: new Set(),
      dragging: false,
      lastMouse: [0, 0],
    };

    // --- Buffers / VAOs ---
    const ptVao = gl.createVertexArray();
    const ptPosBuf = gl.createBuffer();
    const ptColBuf = gl.createBuffer();
    const lineVao = gl.createVertexArray();
    const linePosBuf = gl.createBuffer();
    const lineColBuf = gl.createBuffer();
    const gridVao = gl.createVertexArray();
    const gridPosBuf = gl.createBuffer();
    const gridColBuf = gl.createBuffer();

    function setupLineVao(vao, posBuf, colBuf) {
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.bindVertexArray(null);
    }

    function buildFloorGrid(center, radius, yMin, whiteBg) {
      const half = Math.max(radius * 2.4, 1.0);
      const steps = 20;
      const step = (half * 2) / steps;
      const y = yMin - radius * 0.04;
      const verts = [];
      const cols = [];
      const colMain = whiteBg ? [210, 218, 228] : [55, 65, 81];
      const colCenter = whiteBg ? [175, 190, 210] : [80, 95, 120];

      for (let i = 0; i <= steps; i++) {
        const offset = -half + i * step;
        const c = i === steps / 2 ? colCenter : colMain;
        verts.push(center[0] - half, y, center[2] + offset, center[0] + half, y, center[2] + offset);
        verts.push(center[0] + offset, y, center[2] - half, center[0] + offset, y, center[2] + half);
        for (let k = 0; k < 4; k++) cols.push(c[0], c[1], c[2]);
      }
      state.gridCount = verts.length / 3;
      gl.bindBuffer(gl.ARRAY_BUFFER, gridPosBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, gridColBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(cols), gl.STATIC_DRAW);
      setupLineVao(gridVao, gridPosBuf, gridColBuf);
    }

    function setFovUi(fov) {
      state.fov = Math.round(fov);
      document.getElementById("rng-fov").value = state.fov;
      document.getElementById("lbl-fov").textContent = `${state.fov}°`;
    }

    function setTopDownMode(enabled, smooth = true) {
      const btn = document.getElementById("btn-top-pov");
      if (enabled === state.topDownMode) return;
      state.topDownMode = enabled;
      btn.classList.toggle("active", enabled);
      btn.textContent = enabled ? "Exit Top POV (B)" : "Top Map POV (B)";

      if (enabled) {
        state.saved3dPose = {
          pos: [...state.pos],
          yaw: state.yaw,
          pitch: state.pitch,
          fov: state.fov,
        };
        const b = state.mapBounds;
        const cx = (b.minX + b.maxX) * 0.5;
        const cz = (b.minZ + b.maxZ) * 0.5;
        const span = Math.max(b.maxX - b.minX, b.maxZ - b.minZ, state.radius * 1.4);
        const topFov = 48;
        const halfSpan = span * 0.62;
        const dist = halfSpan / Math.tan((topFov * Math.PI) / 360.0);
        const topY = b.maxY + Math.max(dist, state.radius * 1.1);
        setFovUi(topFov);
        if (smooth) {
          state.glide = {
            t: 0,
            dur: 0.45,
            fromPos: [...state.pos],
            toPos: [cx, topY, cz + 0.001],
            fromYaw: state.yaw,
            toYaw: 0,
            fromPitch: state.pitch,
            toPitch: -1.535,
          };
        } else {
          state.pos = [cx, topY, cz + 0.001];
          state.yaw = 0;
          state.pitch = -1.535;
        }
      } else if (state.saved3dPose) {
        const s3 = state.saved3dPose;
        setFovUi(s3.fov);
        if (smooth) {
          state.glide = {
            t: 0,
            dur: 0.4,
            fromPos: [...state.pos],
            toPos: [...s3.pos],
            fromYaw: state.yaw,
            toYaw: s3.yaw,
            fromPitch: state.pitch,
            toPitch: s3.pitch,
          };
        } else {
          state.pos = [...s3.pos];
          state.yaw = s3.yaw;
          state.pitch = s3.pitch;
        }
      }
    }

    function resetView() {
      state.glide = null;
      if (state.topDownMode) {
        state.topDownMode = false;
        const btn = document.getElementById("btn-top-pov");
        btn.classList.remove("active");
        btn.textContent = "Top Map POV (B)";
        setFovUi(70);
      }
      if (state.cameras.length > 0) {
        jumpToCamera(0, false);
      } else {
        state.pos = [state.center[0], state.center[1] + state.radius * 0.25, state.center[2] + state.radius * 1.8];
        const yp = yawPitchFromDir([
          state.center[0] - state.pos[0],
          state.center[1] - state.pos[1],
          state.center[2] - state.pos[2],
        ]);
        state.yaw = yp.yaw;
        state.pitch = yp.pitch;
      }
    }

    function jumpToCamera(idx, smooth = true) {
      if (!state.cameras.length) return;
      if (state.topDownMode) {
        state.topDownMode = false;
        const btn = document.getElementById("btn-top-pov");
        btn.classList.remove("active");
        btn.textContent = "Top Map POV (B)";
        if (state.saved3dPose) setFovUi(state.saved3dPose.fov);
      }
      const clamped = ((idx % state.cameras.length) + state.cameras.length) % state.cameras.length;
      state.activeCamIdx = clamped;
      const cam = state.cameras[clamped];
      const targetPos = [...cam.position];
      const yp = yawPitchFromDir([
        cam.look_at[0] - cam.position[0],
        cam.look_at[1] - cam.position[1],
        cam.look_at[2] - cam.position[2],
      ]);
      if (smooth) {
        state.glide = {
          t: 0,
          dur: 0.35,
          fromPos: [...state.pos],
          toPos: targetPos,
          fromYaw: state.yaw,
          toYaw: yp.yaw,
          fromPitch: state.pitch,
          toPitch: yp.pitch,
        };
      } else {
        state.pos = targetPos;
        state.yaw = yp.yaw;
        state.pitch = yp.pitch;
      }
      document.querySelectorAll(".cam-btn[data-idx]").forEach((el) => {
        el.classList.toggle("active", Number(el.dataset.idx) === clamped);
      });
    }

    const minimapCanvas = document.getElementById("minimap");
    const mctx = minimapCanvas.getContext("2d");

    function worldToMap(wx, wz, size = minimapCanvas.width) {
      const b = state.mapBounds;
      const span = Math.max(b.maxX - b.minX, 1e-4);
      const px = ((wx - b.minX) / span) * size;
      const py = ((wz - b.minZ) / span) * size;
      return [px, py];
    }

    function mapToWorld(px, py, size = minimapCanvas.width) {
      const b = state.mapBounds;
      const span = Math.max(b.maxX - b.minX, 1e-4);
      return [b.minX + (px / size) * span, b.minZ + (py / size) * span];
    }

    function buildMinimapBase(pts, pCols, pointCount, cameras) {
      const size = minimapCanvas.width;
      const off = document.createElement("canvas");
      off.width = size;
      off.height = size;
      const ctx = off.getContext("2d");

      ctx.fillStyle = state.whiteBg ? "#ffffff" : "#0f172a";
      ctx.fillRect(0, 0, size, size);

      const sampleMax = 45000;
      const step = Math.max(1, Math.floor(pointCount / sampleMax));
      const indices = [];
      const xs = [];
      const ys = [];
      const zs = [];
      for (let i = 0; i < pointCount; i += step) {
        indices.push(i);
        xs.push(pts[i * 3]);
        ys.push(pts[i * 3 + 1]);
        zs.push(pts[i * 3 + 2]);
      }

      let minX = -1, maxX = 1, minZ = -1, maxZ = 1, minY = -0.5, maxY = 0.5;
      if (xs.length > 0) {
        xs.sort((a, b) => a - b);
        ys.sort((a, b) => a - b);
        zs.sort((a, b) => a - b);
        const lo = Math.floor(xs.length * 0.01);
        const hi = Math.min(xs.length - 1, Math.floor(xs.length * 0.99));
        minX = xs[lo]; maxX = xs[hi];
        minZ = zs[lo]; maxZ = zs[hi];
        minY = ys[lo]; maxY = ys[hi];
      }
      cameras.forEach((c) => {
        minX = Math.min(minX, c.position[0]); maxX = Math.max(maxX, c.position[0]);
        minZ = Math.min(minZ, c.position[2]); maxZ = Math.max(maxZ, c.position[2]);
      });

      const cx = (minX + maxX) * 0.5;
      const cz = (minZ + maxZ) * 0.5;
      const span = Math.max(maxX - minX, maxZ - minZ, state.radius * 0.5) * 1.24;
      state.mapBounds = {
        minX: cx - span * 0.5,
        maxX: cx + span * 0.5,
        minZ: cz - span * 0.5,
        maxZ: cz + span * 0.5,
        minY,
        maxY,
      };

      // Light map grid
      ctx.strokeStyle = state.whiteBg ? "#eef2f7" : "#1e293b";
      ctx.lineWidth = 1;
      for (let g = 1; g < 8; g++) {
        const p = (size / 8) * g;
        ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, size); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(size, p); ctx.stroke();
      }

      // Draw top-down points sorted bottom-to-top by Y
      const elevStops = [
        [0.00, [61, 13, 184]],
        [0.20, [13, 77, 245]],
        [0.42, [0, 209, 224]],
        [0.62, [26, 235, 56]],
        [0.82, [255, 224, 13]],
        [1.00, [255, 36, 15]],
      ];
      function sampleElevRgb(yVal) {
        const span = Math.max(maxY - minY, 1e-4);
        const t = Math.max(0.0, Math.min(1.0, (yVal - minY) / span));
        for (let s = 0; s < elevStops.length - 1; s++) {
          const [t0, c0] = elevStops[s];
          const [t1, c1] = elevStops[s + 1];
          if (t <= t1 || s === elevStops.length - 2) {
            const f = Math.max(0.0, Math.min(1.0, (t - t0) / Math.max(t1 - t0, 1e-5)));
            return [
              Math.round(c0[0] + (c1[0] - c0[0]) * f),
              Math.round(c0[1] + (c1[1] - c0[1]) * f),
              Math.round(c0[2] + (c1[2] - c0[2]) * f),
            ];
          }
        }
        return [255, 36, 15];
      }
      indices.sort((a, b) => pts[a * 3 + 1] - pts[b * 3 + 1]);
      for (let k = 0; k < indices.length; k++) {
        const idx = indices[k];
        const wx = pts[idx * 3];
        const wy = pts[idx * 3 + 1];
        const wz = pts[idx * 3 + 2];
        const [px, py] = worldToMap(wx, wz, size);
        if (px < 0 || px >= size || py < 0 || py >= size) continue;
        let r = pCols[idx * 3];
        let g = pCols[idx * 3 + 1];
        let b = pCols[idx * 3 + 2];
        if (state.colorMode === 1) {
          const luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
          const shade = Math.max(0.62, Math.min(1.05, 0.70 + 0.34 * luma));
          const [er, eg, eb] = sampleElevRgb(wy);
          r = Math.min(255, Math.round(er * shade));
          g = Math.min(255, Math.round(eg * shade));
          b = Math.min(255, Math.round(eb * shade));
        } else if (state.whiteBg) {
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          if (lum > 215) {
            const scale = 210 / lum;
            r = Math.round(r * scale);
            g = Math.round(g * scale);
            b = Math.round(b * scale);
          }
        }
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(px - 1, py - 1, 2.2, 2.2);
      }

      // Compass label
      ctx.fillStyle = state.whiteBg ? "rgba(71, 85, 105, 0.75)" : "rgba(148, 163, 184, 0.8)";
      ctx.font = "bold 18px system-ui, sans-serif";
      ctx.fillText("N (-Z)", 12, 24);

      state.minimapBase = off;
    }

    function drawMinimap() {
      if (!state.showMinimap || !state.minimapBase) return;
      const size = minimapCanvas.width;
      mctx.clearRect(0, 0, size, size);
      mctx.drawImage(state.minimapBase, 0, 0);

      // Draw tracked camera trajectory & dots
      if (state.showCams && state.cameras.length > 0) {
        if (state.cameras.length >= 2) {
          mctx.strokeStyle = "rgba(2, 132, 199, 0.75)";
          mctx.lineWidth = 2.5;
          mctx.beginPath();
          state.cameras.forEach((c, i) => {
            const [cx, cy] = worldToMap(c.position[0], c.position[2], size);
            if (i === 0) mctx.moveTo(cx, cy);
            else mctx.lineTo(cx, cy);
          });
          mctx.stroke();
        }
        state.cameras.forEach((c, i) => {
          const [cx, cy] = worldToMap(c.position[0], c.position[2], size);
          const [lx, ly] = worldToMap(c.look_at[0], c.look_at[2], size);
          const dx = lx - cx, dy = ly - cy;
          const len = Math.hypot(dx, dy) || 1;
          mctx.strokeStyle = `rgb(${c.color.join(",")})`;
          mctx.lineWidth = 2.5;
          mctx.beginPath();
          mctx.moveTo(cx, cy);
          mctx.lineTo(cx + (dx / len) * 14, cy + (dy / len) * 14);
          mctx.stroke();

          mctx.fillStyle = `rgb(${c.color.join(",")})`;
          mctx.beginPath();
          mctx.arc(cx, cy, i === state.activeCamIdx ? 6.5 : 4.5, 0, Math.PI * 2);
          mctx.fill();
          mctx.strokeStyle = "#ffffff";
          mctx.lineWidth = 1.5;
          mctx.stroke();
        });
      }

      // Draw live player position + 360° FOV cone
      const [px, py] = worldToMap(state.pos[0], state.pos[2], size);
      const heading = Math.atan2(-Math.cos(state.yaw), Math.sin(state.yaw));
      const halfFov = ((state.fov * Math.PI) / 180) * 0.5;
      const coneR = 54;

      mctx.fillStyle = "rgba(2, 132, 199, 0.22)";
      mctx.beginPath();
      mctx.moveTo(px, py);
      mctx.arc(px, py, coneR, heading - halfFov, heading + halfFov);
      mctx.closePath();
      mctx.fill();

      // Player arrow marker
      mctx.save();
      mctx.translate(px, py);
      mctx.rotate(heading);
      mctx.fillStyle = "#0284c7";
      mctx.strokeStyle = "#ffffff";
      mctx.lineWidth = 2.5;
      mctx.beginPath();
      mctx.moveTo(13, 0);
      mctx.lineTo(-8, -8);
      mctx.lineTo(-4, 0);
      mctx.lineTo(-8, 8);
      mctx.closePath();
      mctx.fill();
      mctx.stroke();
      mctx.restore();

      document.getElementById("map-coords").textContent =
        `X:${state.pos[0].toFixed(2)} Z:${state.pos[2].toFixed(2)}`;
    }

    minimapCanvas.addEventListener("click", (e) => {
      const rect = minimapCanvas.getBoundingClientRect();
      const px = ((e.clientX - rect.left) / rect.width) * minimapCanvas.width;
      const py = ((e.clientY - rect.top) / rect.height) * minimapCanvas.height;
      const [wx, wz] = mapToWorld(px, py, minimapCanvas.width);
      state.glide = {
        t: 0,
        dur: 0.28,
        fromPos: [...state.pos],
        toPos: [wx, state.pos[1], wz],
        fromYaw: state.yaw,
        toYaw: state.yaw,
        fromPitch: state.pitch,
        toPitch: state.pitch,
      };
    });

    function renderCameraPills() {
      const host = document.getElementById("cam-pills");
      host.innerHTML = "";
      state.cameras.forEach((cam, i) => {
        const btn = document.createElement("button");
        btn.className = "cam-btn" + (i === 0 ? " active" : "");
        btn.dataset.idx = i;
        btn.innerHTML = `<span class="cam-swatch" style="background:rgb(${cam.color.join(",")})"></span>${i + 1}`;
        btn.onclick = () => jumpToCamera(i, true);
        host.appendChild(btn);
      });
      document.getElementById("bottom-left").style.display = state.cameras.length ? "flex" : "none";
    }

    function renderDepthDrawer(scanId, depthFiles) {
      const list = document.getElementById("depth-list");
      list.innerHTML = "";
      if (!depthFiles.length) {
        list.innerHTML = `<div style="color:var(--muted);font-size:12px;">No depth_vis images found for this scan.</div>`;
        return;
      }
      depthFiles.forEach((fn, idx) => {
        const url = `/api/depth-image?scan=${encodeURIComponent(scanId)}&file=${encodeURIComponent(fn)}`;
        const item = document.createElement("div");
        item.className = "depth-item";
        item.innerHTML = `<img src="${url}" loading="lazy" alt="${fn}" /><div class="depth-cap"><span>Frame ${idx + 1}</span><span>${fn}</span></div>`;
        item.onclick = () => window.open(url, "_blank");
        list.appendChild(item);
      });
    }

    async function loadScan(scanId) {
      const loading = document.getElementById("loading");
      loading.textContent = "Loading 3D scene...";
      loading.classList.remove("done");
      try {
        const resp = await fetch(`/api/scene-bin?scan=${encodeURIComponent(scanId)}`);
        if (!resp.ok) throw new Error(await resp.text());
        const buf = await resp.arrayBuffer();
        const dv = new DataView(buf);
        const headerLen = dv.getUint32(0, true);
        const headerBytes = new Uint8Array(buf, 4, headerLen);
        const meta = JSON.parse(new TextDecoder().decode(headerBytes).replace(/\0+$/, ""));

        let off = 4 + headerLen;
        const ptsLen = meta.pointCount * 3 * 4;
        const pts = new Float32Array(buf, off, meta.pointCount * 3);
        off += ptsLen;

        const pColsRawLen = meta.pointCount * 3;
        const pColsPadLen = (pColsRawLen + 3) & ~3;
        const pCols = new Uint8Array(buf, off, pColsRawLen);
        off += pColsPadLen;

        const linesLen = meta.lineVertexCount * 3 * 4;
        const lines = new Float32Array(buf, off, meta.lineVertexCount * 3);
        off += linesLen;

        const lColsRawLen = meta.lineVertexCount * 3;
        const lCols = new Uint8Array(buf, off, lColsRawLen);

        state.pointCount = meta.pointCount;
        state.lineCount = meta.lineVertexCount;
        state.center = meta.center;
        state.radius = meta.radius;
        state.yMin = meta.yMin;
        state.cameras = meta.cameras || [];

        gl.bindVertexArray(ptVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, ptPosBuf);
        gl.bufferData(gl.ARRAY_BUFFER, pts, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, ptColBuf);
        gl.bufferData(gl.ARRAY_BUFFER, pCols, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);
        gl.bindVertexArray(null);

        gl.bindBuffer(gl.ARRAY_BUFFER, linePosBuf);
        gl.bufferData(gl.ARRAY_BUFFER, lines, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, lineColBuf);
        gl.bufferData(gl.ARRAY_BUFFER, lCols, gl.STATIC_DRAW);
        setupLineVao(lineVao, linePosBuf, lineColBuf);

        buildFloorGrid(state.center, state.radius, state.yMin, state.whiteBg);
        state._lastPts = pts;
        state._lastCols = pCols;
        buildMinimapBase(pts, pCols, state.pointCount, state.cameras);
        renderCameraPills();
        renderDepthDrawer(meta.scanId, meta.depthFiles || []);

        document.getElementById("scene-meta").textContent =
          `${meta.pointCount.toLocaleString()} pts · ${state.cameras.length} cams`;

        resetView();
      } catch (err) {
        alert("Failed to load scene: " + err.message);
      } finally {
        loading.classList.add("done");
      }
    }

    async function init() {
      const resp = await fetch("/api/scans");
      const data = await resp.json();
      state.scans = data.scans || [];
      const sel = document.getElementById("scan-select");
      sel.innerHTML = "";
      state.scans.forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `${s.label} (${s.size_mb} MB)`;
        sel.appendChild(opt);
      });
      if (!state.scans.length) {
        document.getElementById("loading").textContent = "Tidak ada file .glb ditemukan.";
        return;
      }
      sel.onchange = () => loadScan(sel.value);
      await loadScan(state.scans[0].id);
    }

    // --- Input handling ---
    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.floor(window.innerWidth * dpr);
      const h = Math.floor(window.innerHeight * dpr);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
    }
    window.addEventListener("resize", resize);
    resize();

    const btnFps = document.getElementById("btn-fps");
    const crosshair = document.getElementById("crosshair");
    btnFps.onclick = () => canvas.requestPointerLock();
    canvas.ondblclick = () => canvas.requestPointerLock();

    document.addEventListener("pointerlockchange", () => {
      const locked = document.pointerLockElement === canvas;
      canvas.classList.toggle("locked", locked);
      btnFps.classList.toggle("active", locked);
      btnFps.textContent = locked ? "FPS Active (ESC)" : "360° FPS Mode";
      crosshair.style.display = locked ? "block" : "none";
    });

    canvas.addEventListener("mousedown", (e) => {
      if (document.pointerLockElement === canvas) return;
      state.dragging = true;
      state.lastMouse = [e.clientX, e.clientY];
      canvas.classList.add("dragging");
    });
    window.addEventListener("mouseup", () => {
      state.dragging = false;
      canvas.classList.remove("dragging");
    });
    window.addEventListener("mousemove", (e) => {
      const locked = document.pointerLockElement === canvas;
      if (!locked && !state.dragging) return;
      state.glide = null;
      const dx = locked ? e.movementX : e.clientX - state.lastMouse[0];
      const dy = locked ? e.movementY : e.clientY - state.lastMouse[1];
      state.lastMouse = [e.clientX, e.clientY];
      const sens = locked ? 0.0024 : 0.0042;
      state.yaw += dx * sens;
      state.pitch = Math.max(-1.54, Math.min(1.54, state.pitch - dy * sens));
    });

    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (e.altKey) {
        state.fov = Math.max(45, Math.min(110, state.fov + Math.sign(e.deltaY) * 3));
        document.getElementById("rng-fov").value = state.fov;
        document.getElementById("lbl-fov").textContent = `${state.fov}°`;
      } else {
        state.speedMult = Math.max(0.1, Math.min(5.0, +(state.speedMult * (e.deltaY < 0 ? 1.15 : 0.87)).toFixed(2)));
        document.getElementById("rng-speed").value = state.speedMult;
        document.getElementById("lbl-speed").textContent = `${state.speedMult.toFixed(1)}x`;
      }
    }, { passive: false });

    function toggleHud(force) {
      state.hudHidden = force !== undefined ? force : !state.hudHidden;
      document.querySelectorAll(".hud").forEach((el) => el.classList.toggle("hidden", state.hudHidden));
      document.getElementById("hud-restore").style.display = state.hudHidden ? "block" : "none";
    }

    window.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "SELECT" || e.target.tagName === "INPUT")) {
        if (e.code === "Escape") e.target.blur();
        return;
      }
      state.keys.add(e.code);
      if (e.code === "Space") e.preventDefault();
      if (e.code === "KeyR") resetView();
      else if (e.code === "KeyB") setTopDownMode(!state.topDownMode, true);
      else if (e.code === "KeyV") document.getElementById("btn-elev").click();
      else if (e.code === "KeyN") toggleMinimap();
      else if (e.code === "KeyT") document.getElementById("btn-cams").click();
      else if (e.code === "KeyG") document.getElementById("btn-grid").click();
      else if (e.code === "KeyH") toggleHud();
      else if (e.code === "KeyM") document.getElementById("btn-depth").click();
      else if (e.code === "BracketLeft") jumpToCamera(state.activeCamIdx - 1, true);
      else if (e.code === "BracketRight") jumpToCamera(state.activeCamIdx + 1, true);
      else if (e.code.startsWith("Digit")) {
        const n = Number(e.code.replace("Digit", ""));
        if (n >= 1 && n <= state.cameras.length) jumpToCamera(n - 1, true);
      }
    });
    window.addEventListener("keyup", (e) => state.keys.delete(e.code));
    window.addEventListener("blur", () => state.keys.clear());

    // --- UI wiring ---
    document.getElementById("rng-psize").oninput = (e) => {
      state.pointSize = parseFloat(e.target.value);
      document.getElementById("lbl-psize").textContent = state.pointSize.toFixed(1);
    };
    document.getElementById("rng-speed").oninput = (e) => {
      state.speedMult = parseFloat(e.target.value);
      document.getElementById("lbl-speed").textContent = `${state.speedMult.toFixed(1)}x`;
    };
    document.getElementById("rng-fov").oninput = (e) => {
      state.fov = parseInt(e.target.value, 10);
      document.getElementById("lbl-fov").textContent = `${state.fov}°`;
    };
    function toggleMinimap(force) {
      state.showMinimap = force !== undefined ? force : !state.showMinimap;
      document.getElementById("minimap-card").classList.toggle("collapsed", !state.showMinimap);
      document.getElementById("btn-map-toggle").classList.toggle("active", state.showMinimap);
    }

    document.getElementById("btn-top-pov").onclick = () => setTopDownMode(!state.topDownMode, true);
    document.getElementById("btn-map-toggle").onclick = () => toggleMinimap();
    document.getElementById("btn-map-hide").onclick = () => toggleMinimap(false);
    document.getElementById("btn-map-size").onclick = () => {
      document.getElementById("minimap-card").classList.toggle("expanded");
    };
    document.getElementById("btn-reset").onclick = resetView;
    document.getElementById("btn-hide").onclick = () => toggleHud(true);
    document.getElementById("hud-restore").onclick = () => toggleHud(false);
    document.getElementById("btn-prev-cam").onclick = () => jumpToCamera(state.activeCamIdx - 1, true);
    document.getElementById("btn-next-cam").onclick = () => jumpToCamera(state.activeCamIdx + 1, true);

    document.getElementById("btn-cams").onclick = (e) => {
      state.showCams = !state.showCams;
      e.target.classList.toggle("active", state.showCams);
    };
    document.getElementById("btn-grid").onclick = (e) => {
      state.showGrid = !state.showGrid;
      e.target.classList.toggle("active", state.showGrid);
    };
    document.getElementById("btn-round").onclick = (e) => {
      state.roundPts = !state.roundPts;
      e.target.classList.toggle("active", state.roundPts);
    };
    document.getElementById("btn-elev").onclick = (e) => {
      state.colorMode = state.colorMode === 1 ? 0 : 1;
      const isElev = state.colorMode === 1;
      e.target.classList.toggle("active", isElev);
      document.getElementById("elev-legend").classList.toggle("visible", isElev);
      if (state._lastPts) buildMinimapBase(state._lastPts, state._lastCols, state.pointCount, state.cameras);
    };
    document.getElementById("btn-bg").onclick = (e) => {
      state.whiteBg = !state.whiteBg;
      e.target.textContent = state.whiteBg ? "White BG" : "Dark BG";
      document.body.style.background = state.whiteBg ? "#ffffff" : "#111827";
      buildFloorGrid(state.center, state.radius, state.yMin, state.whiteBg);
      if (state._lastPts) buildMinimapBase(state._lastPts, state._lastCols, state.pointCount, state.cameras);
    };
    document.getElementById("btn-depth").onclick = (e) => {
      const drawer = document.getElementById("depth-drawer");
      const open = drawer.classList.toggle("open");
      e.target.classList.toggle("active", open);
    };
    document.getElementById("btn-close-depth").onclick = () => {
      document.getElementById("depth-drawer").classList.remove("open");
      document.getElementById("btn-depth").classList.remove("active");
    };

    // --- Render loop ---
    let lastTime = performance.now();
    function shortestAngle(from, to) {
      return Math.atan2(Math.sin(to - from), Math.cos(to - from));
    }

    function frame(now) {
      const dt = Math.min((now - lastTime) / 1000.0, 0.1);
      lastTime = now;

      if (state.glide) {
        const g = state.glide;
        g.t = Math.min(1.0, g.t + dt / g.dur);
        const s = 1 - Math.pow(1 - g.t, 3);
        state.pos = [
          g.fromPos[0] + (g.toPos[0] - g.fromPos[0]) * s,
          g.fromPos[1] + (g.toPos[1] - g.fromPos[1]) * s,
          g.fromPos[2] + (g.toPos[2] - g.fromPos[2]) * s,
        ];
        state.yaw = g.fromYaw + shortestAngle(g.fromYaw, g.toYaw) * s;
        state.pitch = g.fromPitch + (g.toPitch - g.fromPitch) * s;
        if (g.t >= 1.0) state.glide = null;
      }

      const view = buildViewMatrix(state.pos, state.yaw, state.pitch);
      const sprint = state.keys.has("ShiftLeft") || state.keys.has("ShiftRight") ? 2.5 : 1.0;
      const moveAmt = state.radius * 0.75 * state.speedMult * sprint * dt;
      const k = state.keys;
      let moved = false;
      const moveFwd = state.topDownMode
        ? [Math.sin(state.yaw), 0, -Math.cos(state.yaw)]
        : view.fwd;
      const moveRight = state.topDownMode
        ? [Math.cos(state.yaw), 0, Math.sin(state.yaw)]
        : view.right;

      if (k.has("KeyW") || k.has("ArrowUp")) {
        state.pos[0] += moveFwd[0] * moveAmt; state.pos[1] += moveFwd[1] * moveAmt; state.pos[2] += moveFwd[2] * moveAmt; moved = true;
      }
      if (k.has("KeyS") || k.has("ArrowDown")) {
        state.pos[0] -= moveFwd[0] * moveAmt; state.pos[1] -= moveFwd[1] * moveAmt; state.pos[2] -= moveFwd[2] * moveAmt; moved = true;
      }
      if (k.has("KeyD") || k.has("ArrowRight")) {
        state.pos[0] += moveRight[0] * moveAmt; state.pos[1] += moveRight[1] * moveAmt; state.pos[2] += moveRight[2] * moveAmt; moved = true;
      }
      if (k.has("KeyA") || k.has("ArrowLeft")) {
        state.pos[0] -= moveRight[0] * moveAmt; state.pos[1] -= moveRight[1] * moveAmt; state.pos[2] -= moveRight[2] * moveAmt; moved = true;
      }
      if (k.has("Space") || k.has("KeyE")) { state.pos[1] += moveAmt; moved = true; }
      if (k.has("KeyC") || k.has("KeyQ")) { state.pos[1] -= moveAmt; moved = true; }
      if (moved) state.glide = null;

      drawMinimap();

      resize();
      gl.enable(gl.DEPTH_TEST);
      if (state.whiteBg) gl.clearColor(1.0, 1.0, 1.0, 1.0);
      else gl.clearColor(0.07, 0.09, 0.13, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      const aspect = canvas.width / Math.max(canvas.height, 1);
      const proj = perspective(state.fov, aspect, Math.max(state.radius * 0.005, 0.002), Math.max(state.radius * 120.0, 50.0));
      const mvp = multiplyMat4(proj, view.mat);

      if (state.showGrid && state.gridCount > 0) {
        gl.useProgram(lineProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "uMVP"), false, mvp);
        gl.bindVertexArray(gridVao);
        gl.drawArrays(gl.LINES, 0, state.gridCount);
      }

      if (state.pointCount > 0) {
        gl.useProgram(ptProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(ptProg, "uMVP"), false, mvp);
        gl.uniform1f(gl.getUniformLocation(ptProg, "uPointSize"), state.pointSize * Math.min(window.devicePixelRatio || 1, 2));
        gl.uniform1i(gl.getUniformLocation(ptProg, "uRound"), state.roundPts ? 1 : 0);
        gl.uniform1i(gl.getUniformLocation(ptProg, "uColorMode"), state.colorMode);
        gl.uniform1f(gl.getUniformLocation(ptProg, "uElevMin"), state.mapBounds.minY);
        gl.uniform1f(gl.getUniformLocation(ptProg, "uElevMax"), Math.max(state.mapBounds.maxY, state.mapBounds.minY + 1e-4));
        gl.bindVertexArray(ptVao);
        gl.drawArrays(gl.POINTS, 0, state.pointCount);
      }

      if (state.showCams && state.lineCount > 0) {
        gl.useProgram(lineProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "uMVP"), false, mvp);
        gl.bindVertexArray(lineVao);
        gl.drawArrays(gl.LINES, 0, state.lineCount);
      }

      requestAnimationFrame(frame);
    }

    init().then(() => requestAnimationFrame(frame));
  })();
  </script>
</body>
</html>
"""


def create_explorer_app(target: str = "workspace") -> FastAPI:
    """Create the FastAPI application for the custom 3D WASD explorer."""
    root_dir, scans = discover_scans(Path(target))
    scan_map = {s["id"]: s for s in scans}

    app = FastAPI(title="ROV Dome 3D Explorer")

    def _resolve_scan(scan_id: str | None) -> dict[str, Any]:
        nonlocal scans, scan_map
        _, scans = discover_scans(Path(target))
        scan_map = {s["id"]: s for s in scans}
        if not scans:
            raise HTTPException(status_code=404, detail="No scene.glb files found")
        if not scan_id:
            return scans[0]
        if scan_id not in scan_map:
            raise HTTPException(status_code=404, detail=f"Scan not found: {scan_id}")
        return scan_map[scan_id]

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(EXPLORER_HTML)

    @app.get("/api/scans")
    def list_scans() -> dict[str, Any]:
        nonlocal scans, scan_map
        _, scans = discover_scans(Path(target))
        scan_map = {s["id"]: s for s in scans}
        return {
            "root": str(root_dir),
            "scans": [
                {
                    "id": s["id"],
                    "label": s["label"],
                    "size_mb": s["size_mb"],
                    "depth_count": len(s["depth_files"]),
                }
                for s in scans
            ],
        }

    @app.get("/api/scene-bin")
    def scene_binary(scan: str | None = Query(default=None)) -> Response:
        meta = _resolve_scan(scan)
        payload = encode_scene_binary(meta["glb_path"], meta)
        return Response(content=payload, media_type="application/octet-stream")

    @app.get("/api/depth-image")
    def depth_image(scan: str = Query(...), file: str = Query(...)) -> FileResponse:
        meta = _resolve_scan(scan)
        depth_dir = (meta["scan_dir"] / "depth_vis").resolve()
        file_path = (depth_dir / file).resolve()
        if not file_path.is_relative_to(depth_dir) or not file_path.is_file():
            raise HTTPException(status_code=404, detail="Depth image not found")
        return FileResponse(str(file_path))

    return app


def start_explorer(
    target: str = "workspace",
    host: str = "127.0.0.1",
    port: int = 8090,
    open_browser: bool = True,
) -> None:
    """Launch the custom 3D WASD explorer website."""
    app = create_explorer_app(target=target)
    url = f"http://{host}:{port}"
    print(f"ROV Dome 3D Explorer running at {url}")
    if open_browser:
        threading.Timer(0.6, webbrowser.open, args=[url]).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")

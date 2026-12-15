# flake8: noqa: E402
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Refactored Depth Anything 3 CLI
Clean, modular command-line interface
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
import typer

from depth_anything_3.services import (
    calibrate_camera_air,
    evaluate_2d_straightness_batch,
    export_run_evaluation_csvs,
    run_dome_reconstruction,
    run_live_cam,
    start_explorer,
    start_server,
    view_glb_in_open3d,
)
from depth_anything_3.services.gallery import gallery as gallery_main
from depth_anything_3.services.inference_service import run_inference
from depth_anything_3.services.input_handlers import (
    ColmapHandler,
    ImageHandler,
    ImagesHandler,
    InputHandler,
    VideoHandler,
    parse_export_feat,
)
from depth_anything_3.utils.constants import (
    DEFAULT_EXPORT_DIR,
    DEFAULT_GALLERY_DIR,
    DEFAULT_GRADIO_DIR,
    DEFAULT_MODEL,
)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

app = typer.Typer(help="Depth Anything 3 - Video depth estimation CLI", add_completion=False)


# ============================================================================
# Input type detection utilities
# ============================================================================

# Supported file extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm", ".m4v"}


def detect_input_type(input_path: str) -> str:
    """
    Detect input type from path.

    Returns:
        - "image": Single image file
        - "images": Directory containing images
        - "video": Video file
        - "colmap": COLMAP directory structure
        - "unknown": Cannot determine type
    """
    if not os.path.exists(input_path):
        return "unknown"

    # Check if it's a file
    if os.path.isfile(input_path):
        ext = os.path.splitext(input_path)[1].lower()
        if ext in IMAGE_EXTENSIONS:
            return "image"
        elif ext in VIDEO_EXTENSIONS:
            return "video"
        return "unknown"

    # Check if it's a directory
    if os.path.isdir(input_path):
        # Check for COLMAP structure
        images_dir = os.path.join(input_path, "images")
        sparse_dir = os.path.join(input_path, "sparse")

        if os.path.isdir(images_dir) and os.path.isdir(sparse_dir):
            return "colmap"

        # Check if directory contains image files
        for item in os.listdir(input_path):
            item_path = os.path.join(input_path, item)
            if os.path.isfile(item_path):
                ext = os.path.splitext(item)[1].lower()
                if ext in IMAGE_EXTENSIONS:
                    return "images"

        return "unknown"

    return "unknown"


# ============================================================================
# Common parameters and configuration
# ============================================================================

# ============================================================================
# Inference commands
# ============================================================================


@app.command()
def auto(
    input_path: str = typer.Argument(
        ..., help="Path to input (image, directory, video, or COLMAP)"
    ),
    model_dir: str = typer.Option(DEFAULT_MODEL, help="Model directory path"),
    export_dir: str = typer.Option(DEFAULT_EXPORT_DIR, help="Export directory"),
    export_format: str = typer.Option("glb", help="Export format"),
    device: str = typer.Option("cuda", help="Device to use"),
    use_backend: bool = typer.Option(False, help="Use backend service for inference"),
    backend_url: str = typer.Option(
        "http://localhost:8008", help="Backend URL (default: http://localhost:8008)"
    ),
    process_res: int = typer.Option(504, help="Processing resolution"),
    process_res_method: str = typer.Option(
        "upper_bound_resize", help="Processing resolution method"
    ),
    export_feat: str = typer.Option(
        "",
        help="[FEAT_VIS]Export features from specified layers using comma-separated indices (e.g., '0,1,2').",
    ),
    auto_cleanup: bool = typer.Option(
        False, help="Automatically clean export directory if it exists (no prompt)"
    ),
    # Video-specific options
    fps: float = typer.Option(1.0, help="[Video] Sampling FPS for frame extraction"),
    # COLMAP-specific options
    sparse_subdir: str = typer.Option(
        "", help="[COLMAP] Sparse reconstruction subdirectory (e.g., '0' for sparse/0/)"
    ),
    align_to_input_ext_scale: bool = typer.Option(
        True, help="[COLMAP] Align prediction to input extrinsics scale"
    ),
    # Pose estimation options
    use_ray_pose: bool = typer.Option(
        False, help="Use ray-based pose estimation instead of camera decoder"
    ),
    ref_view_strategy: str = typer.Option(
        "saddle_balanced",
        help="Reference view selection strategy: empty, first, middle, saddle_balanced, saddle_sim_range",
    ),
    # GLB export options
    conf_thresh_percentile: float = typer.Option(
        40.0, help="[GLB] Lower percentile for adaptive confidence threshold"
    ),
    num_max_points: int = typer.Option(
        1_000_000, help="[GLB] Maximum number of points in the point cloud"
    ),
    show_cameras: bool = typer.Option(
        True, help="[GLB] Show camera wireframes in the exported scene"
    ),
    # Feat_vis export options
    feat_vis_fps: int = typer.Option(15, help="[FEAT_VIS] Frame rate for output video"),
):
    """
    Automatically detect input type and run appropriate processing.

    Supports:
    - Single image file (.jpg, .png, etc.)
    - Directory of images
    - Video file (.mp4, .avi, etc.)
    - COLMAP directory (with 'images' and 'sparse' subdirectories)
    """
    # Detect input type
    input_type = detect_input_type(input_path)

    if input_type == "unknown":
        typer.echo(f"❌ Error: Cannot determine input type for: {input_path}", err=True)
        typer.echo("Supported inputs:", err=True)
        typer.echo("  - Single image file (.jpg, .png, etc.)", err=True)
        typer.echo("  - Directory containing images", err=True)
        typer.echo("  - Video file (.mp4, .avi, etc.)", err=True)
        typer.echo("  - COLMAP directory (with 'images/' and 'sparse/' subdirectories)", err=True)
        raise typer.Exit(1)

    # Display detected type
    typer.echo(f"🔍 Detected input type: {input_type.upper()}")
    typer.echo(f"📁 Input path: {input_path}")
    typer.echo()

    # Determine backend URL based on use_backend flag
    final_backend_url = backend_url if use_backend else None

    # Parse export_feat parameter
    export_feat_layers = parse_export_feat(export_feat)

    # Route to appropriate handler
    if input_type == "image":
        typer.echo("Processing single image...")
        # Process input
        image_files = ImageHandler.process(input_path)

        # Handle export directory
        export_dir = InputHandler.handle_export_dir(export_dir, auto_cleanup)

        # Run inference
        run_inference(
            image_paths=image_files,
            export_dir=export_dir,
            model_dir=model_dir,
            device=device,
            backend_url=final_backend_url,
            export_format=export_format,
            process_res=process_res,
            process_res_method=process_res_method,
            export_feat_layers=export_feat_layers,
            use_ray_pose=use_ray_pose,
            ref_view_strategy=ref_view_strategy,
            conf_thresh_percentile=conf_thresh_percentile,
            num_max_points=num_max_points,
            show_cameras=show_cameras,
            feat_vis_fps=feat_vis_fps,
        )

    elif input_type == "images":
        typer.echo("Processing directory of images...")
        # Process input - use default extensions
        image_files = ImagesHandler.process(input_path, "png,jpg,jpeg")

        # Handle export directory
        export_dir = InputHandler.handle_export_dir(export_dir, auto_cleanup)

        # Run inference
        run_inference(
            image_paths=image_files,
            export_dir=export_dir,
            model_dir=model_dir,
            device=device,
            backend_url=final_backend_url,
            export_format=export_format,
            process_res=process_res,
            process_res_method=process_res_method,
            export_feat_layers=export_feat_layers,
            use_ray_pose=use_ray_pose,
            ref_view_strategy=ref_view_strategy,
            conf_thresh_percentile=conf_thresh_percentile,
            num_max_points=num_max_points,
            show_cameras=show_cameras,
            feat_vis_fps=feat_vis_fps,
        )

    elif input_type == "video":
        typer.echo(f"Processing video with FPS={fps}...")
        # Handle export directory
        export_dir = InputHandler.handle_export_dir(export_dir, auto_cleanup)

        # Process input
        image_files = VideoHandler.process(input_path, export_dir, fps)

        # Run inference
        run_inference(
            image_paths=image_files,
            export_dir=export_dir,
            model_dir=model_dir,
            device=device,
            backend_url=final_backend_url,
            export_format=export_format,
            process_res=process_res,
            process_res_method=process_res_method,
            export_feat_layers=export_feat_layers,
            use_ray_pose=use_ray_pose,
            ref_view_strategy=ref_view_strategy,
            conf_thresh_percentile=conf_thresh_percentile,
            num_max_points=num_max_points,
            show_cameras=show_cameras,
            feat_vis_fps=feat_vis_fps,
        )

    elif input_type == "colmap":
        typer.echo(
            f"Processing COLMAP directory (sparse subdirectory: '{sparse_subdir or 'default'}')..."
        )
        # Process input
        image_files, extrinsics, intrinsics = ColmapHandler.process(input_path, sparse_subdir)

        # Handle export directory
        export_dir = InputHandler.handle_export_dir(export_dir, auto_cleanup)

        # Run inference
        run_inference(
            image_paths=image_files,
            export_dir=export_dir,
            model_dir=model_dir,
            device=device,
            backend_url=final_backend_url,
            export_format=export_format,
            process_res=process_res,
            process_res_method=process_res_method,
            export_feat_layers=export_feat_layers,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            align_to_input_ext_scale=align_to_input_ext_scale,
            use_ray_pose=use_ray_pose,
            ref_view_strategy=ref_view_strategy,
            conf_thresh_percentile=conf_thresh_percentile,
            num_max_points=num_max_points,
            show_cameras=show_cameras,
            feat_vis_fps=feat_vis_fps,
        )

    typer.echo()
    typer.echo("✅ Processing completed successfully!")


@app.command()
def image(
    image_path: str = typer.Argument(..., help="Path to input image file"),
    model_dir: str = typer.Option(DEFAULT_MODEL, help="Model directory path"),
    export_dir: str = typer.Option(DEFAULT_EXPORT_DIR, help="Export directory"),
    export_format: str = typer.Option("glb", help="Export format"),
    device: str = typer.Option("cuda", help="Device to use"),
    use_backend: bool = typer.Option(False, help="Use backend service for inference"),
    backend_url: str = typer.Option(
        "http://localhost:8008", help="Backend URL (default: http://localhost:8008)"
    ),
    process_res: int = typer.Option(504, help="Processing resolution"),
    process_res_method: str = typer.Option(
        "upper_bound_resize", help="Processing resolution method"
    ),
    export_feat: str = typer.Option(
        "",
        help="[FEAT_VIS] Export features from specified layers using comma-separated indices (e.g., '0,1,2').",
    ),
    auto_cleanup: bool = typer.Option(
        False, help="Automatically clean export directory if it exists (no prompt)"
    ),
    # Pose estimation options
    use_ray_pose: bool = typer.Option(
        False, help="Use ray-based pose estimation instead of camera decoder"
    ),
    ref_view_strategy: str = typer.Option(
        "saddle_balanced",
        help="Reference view selection strategy: empty, first, middle, saddle_balanced, saddle_sim_range",
    ),
    # GLB export options
    conf_thresh_percentile: float = typer.Option(
        40.0, help="[GLB] Lower percentile for adaptive confidence threshold"
    ),
    num_max_points: int = typer.Option(
        1_000_000, help="[GLB] Maximum number of points in the point cloud"
    ),
    show_cameras: bool = typer.Option(
        True, help="[GLB] Show camera wireframes in the exported scene"
    ),
    # Feat_vis export options
    feat_vis_fps: int = typer.Option(15, help="[FEAT_VIS] Frame rate for output video"),
):
    """Run camera pose and depth estimation on a single image."""
    # Process input
    image_files = ImageHandler.process(image_path)

    # Handle export directory
    export_dir = InputHandler.handle_export_dir(export_dir, auto_cleanup)

    # Parse export_feat parameter
    export_feat_layers = parse_export_feat(export_feat)

    # Determine backend URL based on use_backend flag
    final_backend_url = backend_url if use_backend else None

    # Run inference
    run_inference(
        image_paths=image_files,
        export_dir=export_dir,
        model_dir=model_dir,
        device=device,
        backend_url=final_backend_url,
        export_format=export_format,
        process_res=process_res,
        process_res_method=process_res_method,
        export_feat_layers=export_feat_layers,
        use_ray_pose=use_ray_pose,
        ref_view_strategy=ref_view_strategy,
        conf_thresh_percentile=conf_thresh_percentile,
        num_max_points=num_max_points,
        show_cameras=show_cameras,
        feat_vis_fps=feat_vis_fps,
    )


@app.command()
def images(
    images_dir: str = typer.Argument(..., help="Path to directory containing input images"),
    image_extensions: str = typer.Option(
        "png,jpg,jpeg", help="Comma-separated image file extensions to process"
    ),
    model_dir: str = typer.Option(DEFAULT_MODEL, help="Model directory path"),
    export_dir: str = typer.Option(DEFAULT_EXPORT_DIR, help="Export directory"),
    export_format: str = typer.Option("glb", help="Export format"),
    device: str = typer.Option("cuda", help="Device to use"),
    use_backend: bool = typer.Option(False, help="Use backend service for inference"),
    backend_url: str = typer.Option(
        "http://localhost:8008", help="Backend URL (default: http://localhost:8008)"
    ),
    process_res: int = typer.Option(504, help="Processing resolution"),
    process_res_method: str = typer.Option(
        "upper_bound_resize", help="Processing resolution method"
    ),
    export_feat: str = typer.Option(
        "",
        help="[FEAT_VIS] Export features from specified layers using comma-separated indices (e.g., '0,1,2').",
    ),
    auto_cleanup: bool = typer.Option(
        False, help="Automatically clean export directory if it exists (no prompt)"
    ),
    # Pose estimation options
    use_ray_pose: bool = typer.Option(
        False, help="Use ray-based pose estimation instead of camera decoder"
    ),
    ref_view_strategy: str = typer.Option(
        "saddle_balanced",
        help="Reference view selection strategy: empty, first, middle, saddle_balanced, saddle_sim_range",
    ),
    # GLB export options
    conf_thresh_percentile: float = typer.Option(
        40.0, help="[GLB] Lower percentile for adaptive confidence threshold"
    ),
    num_max_points: int = typer.Option(
        1_000_000, help="[GLB] Maximum number of points in the point cloud"
    ),
    show_cameras: bool = typer.Option(
        True, help="[GLB] Show camera wireframes in the exported scene"
    ),
    # Feat_vis export options
    feat_vis_fps: int = typer.Option(15, help="[FEAT_VIS] Frame rate for output video"),
):
    """Run camera pose and depth estimation on a directory of images."""
    # Process input
    image_files = ImagesHandler.process(images_dir, image_extensions)

    # Handle export directory
    export_dir = InputHandler.handle_export_dir(export_dir, auto_cleanup)

    # Parse export_feat parameter
    export_feat_layers = parse_export_feat(export_feat)

    # Determine backend URL based on use_backend flag
    final_backend_url = backend_url if use_backend else None

    # Run inference
    run_inference(
        image_paths=image_files,
        export_dir=export_dir,
        model_dir=model_dir,
        device=device,
        backend_url=final_backend_url,
        export_format=export_format,
        process_res=process_res,
        process_res_method=process_res_method,
        export_feat_layers=export_feat_layers,
        use_ray_pose=use_ray_pose,
        ref_view_strategy=ref_view_strategy,
        conf_thresh_percentile=conf_thresh_percentile,
        num_max_points=num_max_points,
        show_cameras=show_cameras,
        feat_vis_fps=feat_vis_fps,
    )


@app.command()
def colmap(
    colmap_dir: str = typer.Argument(
        ..., help="Path to COLMAP directory containing 'images' and 'sparse' subdirectories"
    ),
    sparse_subdir: str = typer.Option(
        "", help="Sparse reconstruction subdirectory (e.g., '0' for sparse/0/, empty for sparse/)"
    ),
    align_to_input_ext_scale: bool = typer.Option(
        True, help="Align prediction to input extrinsics scale"
    ),
    model_dir: str = typer.Option(DEFAULT_MODEL, help="Model directory path"),
    export_dir: str = typer.Option(DEFAULT_EXPORT_DIR, help="Export directory"),
    export_format: str = typer.Option("glb", help="Export format"),
    device: str = typer.Option("cuda", help="Device to use"),
    use_backend: bool = typer.Option(False, help="Use backend service for inference"),
    backend_url: str = typer.Option(
        "http://localhost:8008", help="Backend URL (default: http://localhost:8008)"
    ),
    process_res: int = typer.Option(504, help="Processing resolution"),
    process_res_method: str = typer.Option(
        "upper_bound_resize", help="Processing resolution method"
    ),
    export_feat: str = typer.Option(
        "",
        help="Export features from specified layers using comma-separated indices (e.g., '0,1,2').",
    ),
    auto_cleanup: bool = typer.Option(
        False, help="Automatically clean export directory if it exists (no prompt)"
    ),
    # Pose estimation options
    use_ray_pose: bool = typer.Option(
        False, help="Use ray-based pose estimation instead of camera decoder"
    ),
    ref_view_strategy: str = typer.Option(
        "saddle_balanced",
        help="Reference view selection strategy: empty, first, middle, saddle_balanced, saddle_sim_range",
    ),
    # GLB export options
    conf_thresh_percentile: float = typer.Option(
        40.0, help="[GLB] Lower percentile for adaptive confidence threshold"
    ),
    num_max_points: int = typer.Option(
        1_000_000, help="[GLB] Maximum number of points in the point cloud"
    ),
    show_cameras: bool = typer.Option(
        True, help="[GLB] Show camera wireframes in the exported scene"
    ),
    # Feat_vis export options
    feat_vis_fps: int = typer.Option(15, help="[FEAT_VIS] Frame rate for output video"),
):
    """Run pose conditioned depth estimation on COLMAP data."""
    # Process input
    image_files, extrinsics, intrinsics = ColmapHandler.process(colmap_dir, sparse_subdir)

    # Handle export directory
    export_dir = InputHandler.handle_export_dir(export_dir, auto_cleanup)

    # Parse export_feat parameter
    export_feat_layers = parse_export_feat(export_feat)

    # Determine backend URL based on use_backend flag
    final_backend_url = backend_url if use_backend else None

    # Run inference
    run_inference(
        image_paths=image_files,
        export_dir=export_dir,
        model_dir=model_dir,
        device=device,
        backend_url=final_backend_url,
        export_format=export_format,
        process_res=process_res,
        process_res_method=process_res_method,
        export_feat_layers=export_feat_layers,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        align_to_input_ext_scale=align_to_input_ext_scale,
        use_ray_pose=use_ray_pose,
        ref_view_strategy=ref_view_strategy,
        conf_thresh_percentile=conf_thresh_percentile,
        num_max_points=num_max_points,
        show_cameras=show_cameras,
        feat_vis_fps=feat_vis_fps,
    )


@app.command()
def video(
    video_path: str = typer.Argument(..., help="Path to input video file"),
    fps: float = typer.Option(1.0, help="Sampling FPS for frame extraction"),
    model_dir: str = typer.Option(DEFAULT_MODEL, help="Model directory path"),
    export_dir: str = typer.Option(DEFAULT_EXPORT_DIR, help="Export directory"),
    export_format: str = typer.Option("glb", help="Export format"),
    device: str = typer.Option("cuda", help="Device to use"),
    use_backend: bool = typer.Option(False, help="Use backend service for inference"),
    backend_url: str = typer.Option(
        "http://localhost:8008", help="Backend URL (default: http://localhost:8008)"
    ),
    process_res: int = typer.Option(504, help="Processing resolution"),
    process_res_method: str = typer.Option(
        "upper_bound_resize", help="Processing resolution method"
    ),
    export_feat: str = typer.Option(
        "",
        help="[FEAT_VIS] Export features from specified layers using comma-separated indices (e.g., '0,1,2').",
    ),
    auto_cleanup: bool = typer.Option(
        False, help="Automatically clean export directory if it exists (no prompt)"
    ),
    # Pose estimation options
    use_ray_pose: bool = typer.Option(
        False, help="Use ray-based pose estimation instead of camera decoder"
    ),
    ref_view_strategy: str = typer.Option(
        "saddle_balanced",
        help="Reference view selection strategy: empty, first, middle, saddle_balanced, saddle_sim_range",
    ),
    # GLB export options
    conf_thresh_percentile: float = typer.Option(
        40.0, help="[GLB] Lower percentile for adaptive confidence threshold"
    ),
    num_max_points: int = typer.Option(
        1_000_000, help="[GLB] Maximum number of points in the point cloud"
    ),
    show_cameras: bool = typer.Option(
        True, help="[GLB] Show camera wireframes in the exported scene"
    ),
    # Feat_vis export options
    feat_vis_fps: int = typer.Option(15, help="[FEAT_VIS] Frame rate for output video"),
):
    """Run depth estimation on video by extracting frames and processing them."""
    # Handle export directory
    export_dir = InputHandler.handle_export_dir(export_dir, auto_cleanup)

    # Process input
    image_files = VideoHandler.process(video_path, export_dir, fps)

    # Parse export_feat parameter
    export_feat_layers = parse_export_feat(export_feat)

    # Determine backend URL based on use_backend flag
    final_backend_url = backend_url if use_backend else None

    # Run inference
    run_inference(
        image_paths=image_files,
        export_dir=export_dir,
        model_dir=model_dir,
        device=device,
        backend_url=final_backend_url,
        export_format=export_format,
        process_res=process_res,
        process_res_method=process_res_method,
        export_feat_layers=export_feat_layers,
        use_ray_pose=use_ray_pose,
        ref_view_strategy=ref_view_strategy,
        conf_thresh_percentile=conf_thresh_percentile,
        num_max_points=num_max_points,
        show_cameras=show_cameras,
        feat_vis_fps=feat_vis_fps,
    )


# ============================================================================
# Service management commands
# ============================================================================


@app.command()
def backend(
    model_dir: str = typer.Option(DEFAULT_MODEL, help="Model directory path"),
    device: str = typer.Option("cuda", help="Device to use"),
    host: str = typer.Option("127.0.0.1", help="Host to bind to"),
    port: int = typer.Option(8008, help="Port to bind to"),
    gallery_dir: str = typer.Option(DEFAULT_GALLERY_DIR, help="Gallery directory path (optional)"),
    api_key: str = typer.Option(
        None,
        help="Require this API key (X-API-Key header) on inference requests. Falls back "
        "to the DA3_BACKEND_API_KEY env var, or an auto-generated key when binding to a "
        "non-loopback host.",
    ),
    allow_unauthenticated: bool = typer.Option(
        False,
        help="Skip authentication entirely on a non-loopback host, instead of using an "
        "auto-generated API key.",
    ),
):
    """Start model backend service with integrated gallery."""
    typer.echo("=" * 60)
    typer.echo("🚀 Starting Depth Anything 3 Backend Server")
    typer.echo("=" * 60)
    typer.echo(f"Model directory: {model_dir}")
    typer.echo(f"Device: {device}")

    # The gallery directory is also where /inference writes exports, so make sure it
    # exists up front rather than treating a fresh checkout as "no gallery configured".
    if gallery_dir:
        os.makedirs(gallery_dir, exist_ok=True)
        typer.echo(f"Gallery directory: {gallery_dir}")
    else:
        gallery_dir = None

    typer.echo()
    typer.echo("📡 Server URLs (Ctrl/CMD+Click to open):")
    typer.echo(f"  🏠 Home:      http://{host}:{port}")
    typer.echo(f"  📊 Dashboard: http://{host}:{port}/dashboard")
    typer.echo(f"  📈 API Status: http://{host}:{port}/status")

    if gallery_dir:
        typer.echo(f"  🎨 Gallery:   http://{host}:{port}/gallery/")

    typer.echo("=" * 60)

    try:
        start_server(
            model_dir,
            device,
            host,
            port,
            gallery_dir,
            api_key=api_key,
            allow_unauthenticated=allow_unauthenticated,
        )
    except KeyboardInterrupt:
        typer.echo("\n👋 Backend server stopped.")
    except Exception as e:
        typer.echo(f"❌ Failed to start backend: {e}")
        raise typer.Exit(1)


# ============================================================================
# Application launch commands
# ============================================================================


@app.command()
def gradio(
    model_dir: str = typer.Option(DEFAULT_MODEL, help="Model directory path"),
    workspace_dir: str = typer.Option(DEFAULT_GRADIO_DIR, help="Workspace directory path"),
    gallery_dir: str = typer.Option(DEFAULT_GALLERY_DIR, help="Gallery directory path"),
    host: str = typer.Option("127.0.0.1", help="Host address to bind to"),
    port: int = typer.Option(7860, help="Port number to bind to"),
    share: bool = typer.Option(False, help="Create a public link for the app"),
    debug: bool = typer.Option(False, help="Enable debug mode"),
    cache_examples: bool = typer.Option(
        False, help="Pre-cache all example scenes at startup for faster loading"
    ),
    cache_gs_tag: str = typer.Option(
        "",
        help="Tag to match scene names for high-res+3DGS caching (e.g., 'dl3dv'). Scenes containing this tag will use high_res and infer_gs=True; others will use low_res only.",
    ),
):
    """Launch Depth Anything 3 Gradio interactive web application"""
    from depth_anything_3.app.gradio_app import DepthAnything3App

    # Create necessary directories
    os.makedirs(workspace_dir, exist_ok=True)
    os.makedirs(gallery_dir, exist_ok=True)

    typer.echo("Launching Depth Anything 3 Gradio application...")
    typer.echo(f"Model directory: {model_dir}")
    typer.echo(f"Workspace directory: {workspace_dir}")
    typer.echo(f"Gallery directory: {gallery_dir}")
    typer.echo(f"Host: {host}")
    typer.echo(f"Port: {port}")
    typer.echo(f"Share: {share}")
    typer.echo(f"Debug mode: {debug}")
    typer.echo(f"Cache examples: {cache_examples}")
    if cache_examples:
        if cache_gs_tag:
            typer.echo(
                f"Cache GS Tag: '{cache_gs_tag}' (scenes matching this tag will use high-res + 3DGS)"
            )
        else:
            typer.echo(f"Cache GS Tag: None (all scenes will use low-res only)")

    try:
        # Initialize and launch application
        app = DepthAnything3App(
            model_dir=model_dir, workspace_dir=workspace_dir, gallery_dir=gallery_dir
        )

        # Pre-cache examples if requested
        if cache_examples:
            typer.echo("\n" + "=" * 60)
            typer.echo("Pre-caching mode enabled")
            if cache_gs_tag:
                typer.echo(f"Scenes containing '{cache_gs_tag}' will use HIGH-RES + 3DGS")
                typer.echo(f"Other scenes will use LOW-RES only")
            else:
                typer.echo(f"All scenes will use LOW-RES only")
            typer.echo("=" * 60)
            app.cache_examples(
                show_cam=True,
                filter_black_bg=False,
                filter_white_bg=False,
                save_percentage=20.0,
                num_max_points=1000,
                cache_gs_tag=cache_gs_tag,
                gs_trj_mode="smooth",
                gs_video_quality="low",
            )

        # Prepare launch arguments
        launch_kwargs = {"share": share, "debug": debug}

        app.launch(host=host, port=port, **launch_kwargs)

    except KeyboardInterrupt:
        typer.echo("\nGradio application stopped.")
    except Exception as e:
        typer.echo(f"Failed to launch Gradio application: {e}")
        raise typer.Exit(1)


@app.command()
def gallery(
    gallery_dir: str = typer.Option(DEFAULT_GALLERY_DIR, help="Gallery root directory"),
    host: str = typer.Option("127.0.0.1", help="Host address to bind to"),
    port: int = typer.Option(8007, help="Port number to bind to"),
    open_browser: bool = typer.Option(False, help="Open browser after launch"),
):
    """Launch Depth Anything 3 Gallery server"""

    # Validate gallery directory
    if not os.path.exists(gallery_dir):
        raise typer.BadParameter(f"Gallery directory not found: {gallery_dir}")

    typer.echo("Launching Depth Anything 3 Gallery server...")
    typer.echo(f"Gallery directory: {gallery_dir}")
    typer.echo(f"Host: {host}")
    typer.echo(f"Port: {port}")
    typer.echo(f"Auto-open browser: {open_browser}")

    try:
        # Set command line arguments
        import sys

        sys.argv = ["gallery", "--dir", gallery_dir, "--host", host, "--port", str(port)]
        if open_browser:
            sys.argv.append("--open")

        # Launch gallery server
        gallery_main()

    except KeyboardInterrupt:
        typer.echo("\nGallery server stopped.")
    except Exception as e:
        typer.echo(f"Failed to launch Gallery server: {e}")
        raise typer.Exit(1)


@app.command()
def live_cam(
    source: str = typer.Option(
        "0", help="Camera index (e.g. '0') or path to a video file"
    ),
    model_dir: str = typer.Option(
        "depth-anything/DA3-SMALL", help="Model directory or Hugging Face repo ID"
    ),
    device: str = typer.Option(
        "auto", help="Device to use: 'auto', 'cpu', or 'cuda'"
    ),
    process_res: int = typer.Option(
        336, help="Live depth processing resolution (lower is faster on CPU)"
    ),
    process_res_method: str = typer.Option(
        "upper_bound_resize", help="Processing resolution method"
    ),
    export_dir: str = typer.Option(
        "workspace/live_cam", help="Directory for snapshots and 3D reconstructions"
    ),
    recon_res: int = typer.Option(
        504, help="Processing resolution when reconstructing 3D scene (press R)"
    ),
    auto_capture_interval: float = typer.Option(
        0.0, help="Auto-capture keyframe interval in seconds (0 disables at startup)"
    ),
    width: int = typer.Option(640, help="Preferred webcam capture width"),
    height: int = typer.Option(480, help="Preferred webcam capture height"),
):
    """Launch live webcam depth preview with slow-pan 3D reconstruction."""
    try:
        run_live_cam(
            source=source,
            model_dir=model_dir,
            device=device,
            process_res=process_res,
            process_res_method=process_res_method,
            export_dir=export_dir,
            recon_res=recon_res,
            auto_capture_interval=auto_capture_interval,
            width=width,
            height=height,
        )
    except KeyboardInterrupt:
        typer.echo("\nLive cam stopped.")
    except Exception as e:
        typer.echo(f"❌ Live cam error: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def view(
    target: str = typer.Argument(
        "workspace/live_cam",
        help="Path to a scene.glb file, scan folder, or live_cam root (defaults to latest scan)",
    ),
):
    """Open an exported 3D scene.glb with camera tracking frustums in Open3D."""
    from pathlib import Path

    path = Path(target)
    if path.is_dir():
        direct = path / "scene.glb"
        if direct.exists():
            path = direct
        else:
            candidates = sorted(path.glob("**/scene.glb"), key=lambda p: p.stat().st_mtime)
            if not candidates:
                typer.echo(f"❌ No scene.glb found under: {path}", err=True)
                raise typer.Exit(1)
            path = candidates[-1]
    if not path.exists():
        typer.echo(f"❌ File not found: {path}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Opening {path} ...")
    view_glb_in_open3d(path)


@app.command()
def explore(
    target: str = typer.Argument(
        "workspace",
        help="Path to a scene.glb file, scan folder, or workspace directory",
    ),
    host: str = typer.Option("127.0.0.1", help="Host address to bind to"),
    port: int = typer.Option(8090, help="Port number to bind to"),
    open_browser: bool = typer.Option(True, help="Automatically open in default browser"),
):
    """Launch custom white-background 3D Web Explorer with WASD + 360° game controls."""
    try:
        start_explorer(target=target, host=host, port=port, open_browser=open_browser)
    except KeyboardInterrupt:
        typer.echo("\nExplorer stopped.")
    except Exception as e:
        typer.echo(f"❌ Explorer error: {e}", err=True)
        raise typer.Exit(1)


@app.command("dome-calibrate-air")
def dome_calibrate_air(
    images_dir: str = typer.Argument(..., help="Directory of in-air checkerboard images"),
    cols: int = typer.Option(8, help="Inner checkerboard corners per row (horizontal)"),
    rows: int = typer.Option(6, help="Inner checkerboard corners per column (vertical)"),
    square_mm: float = typer.Option(25.0, help="Checkerboard square size in millimeters"),
    out: str = typer.Option("workspace/dome_calib_air.json", help="Output calibration JSON path"),
    dome_radius_inner_mm: float = typer.Option(51.0, help="Inner dome radius in mm (BlueROV2 default 51)"),
    dome_thickness_mm: float = typer.Option(4.0, help="Dome wall thickness in mm (BlueROV2 default 4)"),
    cd_x_mm: float = typer.Option(0.0, help="Dome center X decentering offset in mm"),
    cd_y_mm: float = typer.Option(0.0, help="Dome center Y decentering offset in mm"),
    cd_z_mm: float = typer.Option(0.0, help="Dome center Z decentering offset in mm"),
    n_water: float = typer.Option(1.333, help="Water refractive index (1.333 fresh / 1.339 sea)"),
):
    """Calibrate camera intrinsics from air checkerboard photos and write dome JSON config."""
    try:
        calib, stats = calibrate_camera_air(
            images_dir,
            cols=cols,
            rows=rows,
            square_mm=square_mm,
            out_json=out,
            dome_center_m=(cd_x_mm / 1000.0, cd_y_mm / 1000.0, cd_z_mm / 1000.0),
            dome_radius_inner_m=dome_radius_inner_mm / 1000.0,
            dome_thickness_m=dome_thickness_mm / 1000.0,
            n_water=n_water,
        )
        typer.echo(
            f"✅ Air calibration saved to {out} "
            f"({stats['detected_images']}/{stats['total_images']} images, RMS={stats['reprojection_rms_px']:.4f} px)"
        )
        typer.echo(
            f"   fx={calib.fx:.2f}, fy={calib.fy:.2f}, cx={calib.cx:.2f}, cy={calib.cy:.2f}"
        )
    except Exception as e:
        typer.echo(f"❌ Calibration error: {e}", err=True)
        raise typer.Exit(1)


@app.command("dome-recon")
def dome_recon(
    input_path: str = typer.Argument(..., help="Input video file or directory of underwater frames"),
    calib: str = typer.Option(..., help="Dome calibration file (.json or Calibmar cameras.txt)"),
    run_name: str = typer.Option("", help="Output subfolder name under workspace/dome_runs"),
    export_root: str = typer.Option("workspace/dome_runs", help="Root folder for dome reconstruction runs"),
    model_dir: str = typer.Option("depth-anything/DA3-SMALL", help="Model repository or path"),
    device: str = typer.Option("auto", help="Device: 'auto', 'cpu', or 'cuda'"),
    process_res: int = typer.Option(336, help="DA3 processing resolution (336 fast CPU, 504 detailed)"),
    fps: float = typer.Option(1.0, help="Sampling FPS when input is a video"),
    max_frames: int = typer.Option(25, help="Max frames processed (evenly sampled; 0 disables cap)"),
    z_ref: Optional[float] = typer.Option(
        None, help="Override nominal Z_ref (m) from calibration file (e.g. 1.0)"
    ),
    crop_margin_pct: float = typer.Option(5.0, help="Inner boundary crop percentage to trim curved borders"),
    focal_scale: float = typer.Option(1.0, help="Virtual pinhole focal scale (>1 zooms in to avoid black borders)"),
    auto_focal_scale: bool = typer.Option(
        False, help="Automatically solve optimal focal scale s* balancing valid FOV & warp RMSE"
    ),
    radius_type: str = typer.Option("inner", help="When reading Calibmar .txt: 'inner' or 'outer' radius"),
    conf_percentile: float = typer.Option(42.0, help="Lower confidence percentile to trim noisy edge points"),
    num_max_points: int = typer.Option(0, help="Max 3D points in scene.glb (0 = adaptive up to 2.5M)"),
    filter_pose_outliers: bool = typer.Option(True, help="Drop isolated 180-deg/teleported pose outlier frames"),
    level_floor: bool = typer.Option(True, help="Auto-level the dominant floor plane horizontally in scene.glb"),
    compare_raw: bool = typer.Option(False, help="Also run Air-0 (uncorrected raw) on exact same frames"),
    rectify_only: bool = typer.Option(False, help="Only export rectified frames (skip DA3 3D inference)"),
):
    """Apply physical 3-media dome-port refraction correction and run DA3-SMALL 3D reconstruction."""
    try:
        report = run_dome_reconstruction(
            input_path=input_path,
            calib_path=calib,
            export_root=export_root,
            run_name=run_name or None,
            model_dir=model_dir,
            device=device,
            process_res=process_res,
            fps=fps,
            max_frames=max_frames,
            z_ref_m=z_ref,
            crop_margin_pct=crop_margin_pct,
            virtual_focal_scale=focal_scale,
            auto_focal_scale=auto_focal_scale,
            radius_type=radius_type,
            conf_thresh_percentile=conf_percentile,
            num_max_points=num_max_points if num_max_points > 0 else None,
            filter_pose_outliers=filter_pose_outliers,
            auto_level_floor=level_floor,
            compare_raw=compare_raw,
            rectify_only=rectify_only,
        )
        rect_info = report["rectification"]
        typer.echo(
            f"✅ Rectified {report['source_info']['selected_frames']} frames "
            f"in {rect_info['rectify_frames_s']}s "
            f"(LUT residual p99.5={rect_info['lut_residual_p995_px']:.4f} px, "
            f"out={rect_info['output_size_wh'][0]}x{rect_info['output_size_wh'][1]})"
        )
        if report["air1_rectified"]:
            r1 = report["air1_rectified"]
            typer.echo(
                f"✅ Air-1 3D saved: {r1['scene_glb']} "
                f"({r1['inference_and_export_s']}s, mean_conf={r1['mean_conf']})"
            )
        if report["air0_raw"]:
            r0 = report["air0_raw"]
            typer.echo(
                f"✅ Air-0 raw 3D saved: {r0['scene_glb']} "
                f"({r0['inference_and_export_s']}s, mean_conf={r0['mean_conf']})"
            )
        if report.get("csv_reports"):
            typer.echo(f"📊 CSV reports: {Path(report['csv_reports']['summary']).parent}")
        typer.echo(f"📄 Full benchmark report: {report['report_path']}")
    except Exception as e:
        typer.echo(f"❌ Dome reconstruction error: {e}", err=True)
        raise typer.Exit(1)


@app.command("dome-eval")
def dome_eval(
    run_dir: str = typer.Argument(..., help="Path to dome_runs/<run_name> folder"),
    out_dir: Optional[str] = typer.Option(
        None, help="Output CSV folder (defaults to <run_dir>/reports_csv)"
    ),
):
    """Compute RANSAC plane flatness, orthogonality angles, confidence, and export CSV reports."""
    try:
        res = export_run_evaluation_csvs(run_dir, out_dir=out_dir)
        typer.echo(f"✅ CSV & chart reports exported to: {res['csv_dir']}")
        for label, path in res["files"].items():
            typer.echo(f"   - CSV {label}: {path}")
        for label, path in res["charts"].items():
            typer.echo(f"   - Chart {label}: {path}")
    except Exception as e:
        typer.echo(f"❌ Dome eval error: {e}", err=True)
        raise typer.Exit(1)


@app.command("dome-eval-2d")
def dome_eval_2d(
    raw_dir: str = typer.Argument(..., help="Raw (Air-0) checkerboard image folder"),
    rect_dir: str = typer.Argument(..., help="Rectified (Air-1) checkerboard image folder"),
    cols: int = typer.Option(8, help="Inner checkerboard corners per row"),
    rows: int = typer.Option(6, help="Inner checkerboard corners per column"),
    out_csv: str = typer.Option(
        "workspace/dome_runs/kelurusan_2d.csv", help="Output CSV path"
    ),
    distance_label: str = typer.Option("", help="Distance label (e.g. '1.0 m')"),
):
    """Measure 2D checkerboard line straightness RMS error (px) for Air-0 vs Air-1 and save CSV."""
    try:
        res = evaluate_2d_straightness_batch(
            raw_dir,
            rect_dir,
            cols=cols,
            rows=rows,
            out_csv=out_csv,
            distance_label=distance_label,
        )
        typer.echo(f"✅ 2D straightness CSV saved: {res['csv_path']} ({len(res['rows'])} images)")
        if res.get("chart_path"):
            typer.echo(f"📈 2D straightness chart: {res['chart_path']}")
    except Exception as e:
        typer.echo(f"❌ Dome 2D eval error: {e}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()

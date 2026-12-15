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
Services module for Depth Anything 3.
"""

from depth_anything_3.services.backend import create_app, start_server
from depth_anything_3.services.dome_metrics import (
    evaluate_2d_straightness_batch,
    export_run_evaluation_csvs,
    measure_checkerboard_straightness_px,
)
from depth_anything_3.services.dome_refraction import (
    DomePortCalibration,
    DomeRectifier,
    calibrate_camera_air,
    load_calibration,
    run_dome_reconstruction,
)
from depth_anything_3.services.explorer import create_explorer_app, start_explorer
from depth_anything_3.services.live_cam import run_live_cam, view_glb_in_open3d

__all__ = [
    "start_server",
    "create_app",
    "evaluate_2d_straightness_batch",
    "export_run_evaluation_csvs",
    "measure_checkerboard_straightness_px",
    "DomePortCalibration",
    "DomeRectifier",
    "calibrate_camera_air",
    "load_calibration",
    "run_dome_reconstruction",
    "create_explorer_app",
    "start_explorer",
    "run_live_cam",
    "view_glb_in_open3d",
]

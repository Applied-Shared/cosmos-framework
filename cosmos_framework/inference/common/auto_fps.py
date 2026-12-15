# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Repository-owned camera FPS policy for Auto inference; no checkpoint edits required."""

import math
from typing import Any

from cosmos_framework.inference.common.multiview_captions import JOINT_CAM_LIDAR_TASK, exported_caption_task

JOINT_DEFAULT_LIDAR_FPS = 10.0


def resolved_joint_lidar_fps(config: Any) -> float:
    """Return the LiDAR sweep rate for joint camera+LiDAR inference."""
    return float(getattr(config, "lidar_fps", None) or JOINT_DEFAULT_LIDAR_FPS)


def is_valid_joint_camera_fps(camera_fps: float, lidar_fps: float) -> bool:
    """Return True when camera_fps is a positive integer multiple of lidar_fps."""
    if not (math.isfinite(camera_fps) and math.isfinite(lidar_fps)) or camera_fps <= 0 or lidar_fps <= 0:
        return False
    stride = camera_fps / lidar_fps
    return stride >= 1 and math.isclose(stride, round(stride))


def auto_camera_fps(metadata: Any, *, repository: str | None = None) -> int | None:
    """Identify Auto by its existing task metadata, or an exact official HF repository ID.

    Both released Auto snapshots record the joint task, including when used for RGB-only
    generation. The plain multiview task covers camera-only Auto exports. A local directory
    name, view count, LiDAR tokenizer or base_fps alone does not identify an Auto checkpoint.
    This policy lives in inference code, not in the immutable checkpoint's config.json.
    """
    if exported_caption_task(metadata) in {JOINT_CAM_LIDAR_TASK, "av_multiview_transfer"} or repository in {
        "nvidia/Cosmos3-Nano-Transfer-Auto",
        "nvidia/Cosmos3-Nano-Sim-Auto",
    }:
        return 30
    return None

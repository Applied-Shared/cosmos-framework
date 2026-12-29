# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Cosmos 3 camera keys and the SDS camera name for each.

The order is NVIDIA's rig order. It is the same table as the WFM service's
``core/cosmos3/camera_keys.go`` and ``sim_auto_camera_captions.go`` in applied3.
Import it from here; do not copy it.
"""

from __future__ import annotations

# (Cosmos camera key, SDS camera name). The SDS name is the RGB file stem under
# rgb/sds/<segment_id>/ and the caption folder under captions/sds/<segment_id>/.
CAMERAS: tuple[tuple[str, str], ...] = (
    ("camera_front_wide_120fov", "FRONT_CENTER"),
    ("camera_cross_right_120fov", "FRONT_RIGHT"),
    ("camera_rear_right_70fov", "REAR_RIGHT"),
    ("camera_rear_tele_30fov", "REAR_CENTER"),
    ("camera_rear_left_70fov", "REAR_LEFT"),
    ("camera_cross_left_120fov", "FRONT_LEFT"),
    ("camera_front_tele_30fov", "FRONT_CENTER_NARROW"),
)

CAMERA_KEYS: tuple[str, ...] = tuple(key for key, _ in CAMERAS)

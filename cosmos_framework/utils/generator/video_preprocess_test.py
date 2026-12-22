# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
import torch
import torchvision.transforms.functional as torchvision_F

from cosmos_framework.utils.generator.video_preprocess import (
    MultiviewOutputSize,
    resize_and_center_crop_tensor,
    resize_multiview_output_video,
    resize_tensor,
    resize_video_frames,
    resolve_multiview_output_hw,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_resize_video_frames_default_matches_center_crop_tensor() -> None:
    frames = torch.randint(0, 255, (2, 3, 40, 50), dtype=torch.uint8)
    assert torch.equal(
        resize_video_frames(frames, target_h=24, target_w=42),
        resize_and_center_crop_tensor(frames, target_h=24, target_w=42),
    )
    assert torch.equal(
        resize_video_frames(frames, target_h=24, target_w=42, interpolation=torchvision_F.InterpolationMode.BICUBIC),
        resize_and_center_crop_tensor(
            frames, target_h=24, target_w=42, interpolation=torchvision_F.InterpolationMode.BICUBIC
        ),
    )


def test_resize_video_frames_direct_resize_preserves_5_4_vertical_fov() -> None:
    # 5:4 frame (40x50) with distinct top and bottom bands that center-crop to 16:9 (24x42) drops.
    frames = torch.zeros((2, 3, 40, 50), dtype=torch.uint8)
    frames[:, 0, :4, :] = 255
    frames[:, 2, -4:, :] = 255

    cropped = resize_video_frames(frames, target_h=24, target_w=42, resize_mode="center_crop")
    stretched = resize_video_frames(frames, target_h=24, target_w=42, resize_mode="direct_resize")

    assert cropped.shape == (2, 3, 24, 42)
    assert stretched.shape == (2, 3, 24, 42)
    assert int(cropped[:, 0, 0, :].max()) == 0
    assert int(cropped[:, 2, -1, :].max()) == 0
    assert int(stretched[:, 0, 0, :].min()) > 200
    assert int(stretched[:, 2, -1, :].min()) > 200


def test_resize_video_frames_and_output_hw_reject_unknown_modes() -> None:
    frames = torch.zeros((2, 3, 16, 24), dtype=torch.uint8)
    with pytest.raises(ValueError, match="Unsupported resize_mode"):
        resize_video_frames(frames, target_h=16, target_w=24, resize_mode="letterbox")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported output_size"):
        resolve_multiview_output_hw((40, 50), (24, 42), output_size="4k")  # type: ignore[arg-type]


def test_resize_tensor_noop_when_size_matches() -> None:
    frames = torch.randint(0, 255, (2, 3, 16, 24), dtype=torch.uint8)
    assert resize_tensor(frames, 16, 24) is frames


@pytest.mark.parametrize(
    ("source_hw", "model_hw", "output_size", "expected_hw"),
    [
        # Applied MCE2 front (16:9) and side/rear (5:4) cameras at 720p and 480p.
        ((2160, 3840), (720, 1280), "model", (720, 1280)),
        ((1536, 1920), (720, 1280), "model", (720, 1280)),
        ((2160, 3840), (720, 1280), "aspect", (720, 1280)),
        ((1536, 1920), (720, 1280), "aspect", (720, 900)),
        ((720, 900), (720, 1280), "aspect", (720, 900)),
        ((2160, 3840), (480, 832), "aspect", (480, 854)),
        ((1536, 1920), (480, 832), "aspect", (480, 600)),
        ((1536, 1920), (480, 832), "original", (1536, 1920)),
        ((720, 900), (480, 832), "original", (720, 900)),
        # Odd dimensions adjust to even pixels >= 2 for ffmpeg/x264.
        ((721, 901), (480, 832), "original", (720, 900)),
        ((1, 1), (480, 832), "original", (2, 2)),
    ],
)
def test_resolve_multiview_output_hw(
    source_hw: tuple[int, int],
    model_hw: tuple[int, int],
    output_size: MultiviewOutputSize,
    expected_hw: tuple[int, int],
) -> None:
    assert resolve_multiview_output_hw(source_hw, model_hw, output_size=output_size) == expected_hw


@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
def test_resize_multiview_output_video_restores_shape_and_preserves_edges(dtype: torch.dtype) -> None:
    num_frames = 11  # crosses the 8-frame chunk boundary
    if dtype.is_floating_point:
        video = torch.zeros((3, num_frames, 24, 42), dtype=dtype)
        video[0, :, :2, :] = 1.0
        video[2, :, -2:, :] = 1.0
    else:
        video = torch.zeros((3, num_frames, 24, 42), dtype=dtype)
        video[0, :, :2, :] = 255
        video[2, :, -2:, :] = 255

    restored = resize_multiview_output_video(video, (24, 30))
    assert restored.shape == (3, num_frames, 24, 30)
    assert restored.dtype == dtype
    if dtype.is_floating_point:
        assert float(restored.min()) >= 0.0 and float(restored.max()) <= 1.0
        assert float(restored[0, :, 0, :].min()) > 0.9
        assert float(restored[2, :, -1, :].min()) > 0.9
    else:
        assert int(restored[0, :, 0, :].min()) > 230
        assert int(restored[2, :, -1, :].min()) > 230

    assert resize_multiview_output_video(video, (24, 42)) is video

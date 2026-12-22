# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import math
from typing import Literal

import numpy as np
import torch
import torchvision.transforms.functional as torchvision_F
from PIL import Image

MultiviewResizeMode = Literal["center_crop", "direct_resize"]
MultiviewOutputSize = Literal["model", "aspect", "original"]


def resize_tensor(
    frames: torch.Tensor,
    target_h: int,
    target_w: int,
    *,
    interpolation: torchvision_F.InterpolationMode = torchvision_F.InterpolationMode.BILINEAR,
) -> torch.Tensor:
    """Full-frame resize to ``(target_h, target_w)`` without cropping or padding."""
    if frames.dim() < 2:
        raise ValueError(f"Expected image-like tensor with trailing H,W dimensions, got shape {tuple(frames.shape)}.")
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Target size must be positive, got H={target_h}, W={target_w}.")
    orig_h, orig_w = int(frames.shape[-2]), int(frames.shape[-1])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Source size must be positive, got H={orig_h}, W={orig_w}.")
    if (orig_h, orig_w) == (target_h, target_w):
        return frames
    return torchvision_F.resize(frames, [target_h, target_w], interpolation=interpolation, antialias=True)


def resize_video_frames(
    frames: torch.Tensor,
    target_h: int,
    target_w: int,
    *,
    resize_mode: MultiviewResizeMode = "center_crop",
    interpolation: torchvision_F.InterpolationMode = torchvision_F.InterpolationMode.BILINEAR,
) -> torch.Tensor:
    """Resize trailing ``[..., H, W]`` frames according to *resize_mode*."""
    if resize_mode == "center_crop":
        if interpolation == torchvision_F.InterpolationMode.BILINEAR:
            return resize_and_center_crop_tensor(frames, target_h=target_h, target_w=target_w)
        if frames.dim() < 2:
            raise ValueError(
                f"Expected image-like tensor with trailing H,W dimensions, got shape {tuple(frames.shape)}."
            )
        if target_h <= 0 or target_w <= 0:
            raise ValueError(f"Target size must be positive, got H={target_h}, W={target_w}.")
        orig_h, orig_w = int(frames.shape[-2]), int(frames.shape[-1])
        if orig_h <= 0 or orig_w <= 0:
            raise ValueError(f"Source size must be positive, got H={orig_h}, W={orig_w}.")
        scaling_ratio = max(target_w / orig_w, target_h / orig_h)
        resize_h = int(math.ceil(scaling_ratio * orig_h))
        resize_w = int(math.ceil(scaling_ratio * orig_w))
        resized = torchvision_F.resize(frames, [resize_h, resize_w], interpolation=interpolation, antialias=True)
        return torchvision_F.center_crop(resized, [target_h, target_w])
    if resize_mode == "direct_resize":
        return resize_tensor(frames, target_h=target_h, target_w=target_w, interpolation=interpolation)
    raise ValueError(f"Unsupported resize_mode={resize_mode!r}; expected 'center_crop' or 'direct_resize'.")


def _even_floor(value: int) -> int:
    return max(2, value - (value % 2))


def resolve_multiview_output_hw(
    source_hw: tuple[int, int],
    model_hw: tuple[int, int],
    *,
    output_size: MultiviewOutputSize,
) -> tuple[int, int]:
    """Compute even ffmpeg-safe ``(height, width)`` for saving a direct-resized multiview camera.

    - ``"model"``: keep the model canvas ``model_hw``.
    - ``"aspect"``: keep ``model_hw[0]`` height and scale width to preserve ``source_hw`` aspect ratio
      (for example, 5:4 -> 900x720 at 720p or 600x480 at 480p).
    - ``"original"``: restore ``source_hw`` (floored to even pixels for x264 compatibility).
    """
    source_h, source_w = int(source_hw[0]), int(source_hw[1])
    model_h, model_w = int(model_hw[0]), int(model_hw[1])
    if min(source_h, source_w, model_h, model_w) <= 0:
        raise ValueError(f"Dimensions must be positive: source_hw={source_hw}, model_hw={model_hw}.")
    if output_size == "model":
        return (model_h, model_w)
    if output_size == "original":
        return (_even_floor(source_h), _even_floor(source_w))
    if output_size == "aspect":
        target_h = _even_floor(model_h)
        scaled_w = target_h * (source_w / source_h)
        target_w = max(2, int(round(scaled_w / 2.0)) * 2)
        return (target_h, target_w)
    raise ValueError(f"Unsupported output_size={output_size!r}; expected 'model', 'aspect', or 'original'.")


def resize_multiview_output_video(
    video: torch.Tensor,
    target_hw: tuple[int, int],
) -> torch.Tensor:
    """Resize a ``[C, T, H, W]`` per-view video tensor to ``target_hw`` in bounded frame chunks.

    Uses bilinear interpolation with antialiasing to reverse full-frame ``direct_resize``
    without exceeding memory budgets on long or 4K clips.
    """
    if video.ndim != 4:
        raise ValueError(f"Expected [C, T, H, W] video tensor, got shape {tuple(video.shape)}.")
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Target size must be positive, got H={target_h}, W={target_w}.")
    if (int(video.shape[2]), int(video.shape[3])) == (target_h, target_w):
        return video
    channels, num_frames = int(video.shape[0]), int(video.shape[1])
    restored = video.new_empty((channels, num_frames, target_h, target_w))
    is_float = video.is_floating_point()
    for start in range(0, num_frames, 8):
        stop = min(start + 8, num_frames)
        chunk = video[:, start:stop].permute(1, 0, 2, 3)  # [Tc, C, H, W]
        if is_float:
            resized = torchvision_F.resize(
                chunk.float(),
                [target_h, target_w],
                interpolation=torchvision_F.InterpolationMode.BILINEAR,
                antialias=True,
            ).clamp_(0.0, 1.0)
            restored[:, start:stop] = resized.permute(1, 0, 2, 3).to(dtype=video.dtype)
        else:
            resized = torchvision_F.resize(
                chunk,
                [target_h, target_w],
                interpolation=torchvision_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            restored[:, start:stop] = resized.permute(1, 0, 2, 3)
    return restored


def resize_and_center_crop_tensor(frames: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Aspect-ratio-preserving resize followed by center crop."""
    if frames.dim() < 2:
        raise ValueError(f"Expected image-like tensor with trailing H,W dimensions, got shape {tuple(frames.shape)}.")
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Target size must be positive, got H={target_h}, W={target_w}.")
    orig_h, orig_w = int(frames.shape[-2]), int(frames.shape[-1])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Source size must be positive, got H={orig_h}, W={orig_w}.")
    scaling_ratio = max(target_w / orig_w, target_h / orig_h)
    resize_h = int(math.ceil(scaling_ratio * orig_h))
    resize_w = int(math.ceil(scaling_ratio * orig_w))
    resized_frames = torchvision_F.resize(frames, [resize_h, resize_w], antialias=True)  # [...,resize_h,resize_w]
    return torchvision_F.center_crop(resized_frames, [target_h, target_w])  # [...,target_h,target_w]


def resize_and_center_crop_affine(source_hw: tuple[int, int], target_hw: tuple[int, int]) -> torch.Tensor:
    """Source-to-output pixel affine of ``resize_and_center_crop_tensor`` in integer-center coordinates."""
    (orig_h, orig_w), (target_h, target_w) = source_hw, target_hw
    if min(orig_h, orig_w, target_h, target_w) <= 0:
        raise ValueError(f"Image sizes must be positive, got source={source_hw}, target={target_hw}.")
    scaling_ratio = max(target_w / orig_w, target_h / orig_h)
    resize_h = int(math.ceil(scaling_ratio * orig_h))
    resize_w = int(math.ceil(scaling_ratio * orig_w))
    # Matches torchvision center_crop offsets, which round half to even.
    top, left = int(round((resize_h - target_h) / 2.0)), int(round((resize_w - target_w) / 2.0))
    sx, sy = resize_w / orig_w, resize_h / orig_h
    return torch.tensor(  # [3,3]
        [[sx, 0.0, (sx - 1) / 2 - left], [0.0, sy, (sy - 1) / 2 - top], [0.0, 0.0, 1.0]], dtype=torch.float64
    )


def _resize_and_crop_window(
    source_hw: tuple[int, int], target_hw: tuple[int, int], zoom: float, crop_center: tuple[float, float]
) -> tuple[int, int, int, int]:
    """Resized size and crop origin ``(resize_h, resize_w, top, left)`` of ``resize_and_crop_tensor``."""
    (orig_h, orig_w), (target_h, target_w) = source_hw, target_hw
    if min(orig_h, orig_w, target_h, target_w) <= 0:
        raise ValueError(f"Image sizes must be positive, got source={source_hw}, target={target_hw}.")
    if not (math.isfinite(zoom) and zoom >= 1.0):
        raise ValueError(f"Crop zoom must be finite and at least 1, got {zoom}.")
    if not all(0.0 <= fraction <= 1.0 for fraction in crop_center):
        raise ValueError(f"Crop center fractions must lie in [0, 1], got {crop_center}.")
    scaling_ratio = max(target_w / orig_w, target_h / orig_h) * zoom
    resize_h = int(math.ceil(scaling_ratio * orig_h))
    resize_w = int(math.ceil(scaling_ratio * orig_w))
    # Round half to even, as torchvision center_crop does, so (0.5, 0.5) is its center crop.
    top = int(round(crop_center[0] * (resize_h - target_h)))
    left = int(round(crop_center[1] * (resize_w - target_w)))
    return resize_h, resize_w, top, left


def resize_and_crop_tensor(
    frames: torch.Tensor,
    target_h: int,
    target_w: int,
    *,
    zoom: float = 1.0,
    crop_center: tuple[float, float] = (0.5, 0.5),
) -> torch.Tensor:
    """Aspect-ratio-preserving resize to ``zoom`` times the covering size, then a target-size crop.

    ``crop_center`` places the crop along the slack in each axis, (top, left) fractions from 0
    (first rows or columns) to 1 (last); ``zoom=1`` at (0.5, 0.5) is ``resize_and_center_crop_tensor``.
    """
    if frames.dim() < 2:
        raise ValueError(f"Expected image-like tensor with trailing H,W dimensions, got shape {tuple(frames.shape)}.")
    resize_h, resize_w, top, left = _resize_and_crop_window(
        (int(frames.shape[-2]), int(frames.shape[-1])), (target_h, target_w), zoom, crop_center
    )
    resized_frames = torchvision_F.resize(frames, [resize_h, resize_w], antialias=True)  # [...,resize_h,resize_w]
    return resized_frames[..., top : top + target_h, left : left + target_w]  # [...,target_h,target_w]


def resize_and_crop_affine(
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
    *,
    zoom: float = 1.0,
    crop_center: tuple[float, float] = (0.5, 0.5),
) -> torch.Tensor:
    """Source-to-output pixel affine of ``resize_and_crop_tensor`` in integer-center coordinates."""
    resize_h, resize_w, top, left = _resize_and_crop_window(source_hw, target_hw, zoom, crop_center)
    sx, sy = resize_w / source_hw[1], resize_h / source_hw[0]
    return torch.tensor(  # [3,3]
        [[sx, 0.0, (sx - 1) / 2 - left], [0.0, sy, (sy - 1) / 2 - top], [0.0, 0.0, 1.0]], dtype=torch.float64
    )


def tensor_to_pil_images(video_tensor: torch.Tensor, *, channels_first: bool | None = None) -> list[Image.Image]:
    """Convert a video tensor of shape (C, T, H, W) or (T, C, H, W) into a list of PIL images.

    Args:
        video_tensor: Video tensor with shape (C, T, H, W) or (T, C, H, W).
        channels_first: Specify the layout when it cannot be inferred, such as for three-frame RGB videos.
            If omitted, the helper retains its original layout inference.

    Returns:
        One PIL image per frame.
    """
    if channels_first is None:
        channels_first = video_tensor.shape[0] == 3 and video_tensor.shape[1] > 3
    # (C, T, H, W) -> (T, C, H, W)
    if channels_first:
        video_tensor = video_tensor.permute(1, 0, 2, 3)  # [T,C,H,W]

    # (T, C, H, W) -> (T, H, W, C) and detach to CPU numpy.
    video_np = video_tensor.permute(0, 2, 3, 1).cpu().numpy()

    # PIL expects uint8 with values in [0, 255]; rescale floats accordingly.
    if video_np.dtype == np.float32 or video_np.dtype == np.float64:
        if video_np.max() <= 1.0:
            video_np = (video_np * 255).astype(np.uint8)
        else:
            video_np = video_np.astype(np.uint8)

    return [Image.fromarray(frame) for frame in video_np]

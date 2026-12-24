"""Shared image geometry helpers for SAM3 Task3.

SAM3 still receives a square tensor.  ``letterbox`` preserves the source
aspect ratio inside that square and records the valid image window so masks
can be restored without including padding.  ``stretch`` is the legacy path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple

import numpy as np
from PIL import Image as PILImage


PREPROCESS_MODES = ("stretch", "letterbox")


def validate_preprocess_mode(mode: str) -> str:
    mode = str(mode).lower()
    if mode not in PREPROCESS_MODES:
        raise ValueError(
            f"Unknown image preprocess mode '{mode}'. Expected one of: {', '.join(PREPROCESS_MODES)}"
        )
    return mode


@dataclass(frozen=True)
class SpatialTransform:
    """Mapping from a source image to one square SAM3 input."""

    mode: str
    source_width: int
    source_height: int
    target_size: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int

    @property
    def content_box_xyxy(self) -> Tuple[int, int, int, int]:
        return (
            self.pad_left,
            self.pad_top,
            self.pad_left + self.resized_width,
            self.pad_top + self.resized_height,
        )

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "source_width": self.source_width,
            "source_height": self.source_height,
            "target_size": self.target_size,
            "resized_width": self.resized_width,
            "resized_height": self.resized_height,
            "pad_left": self.pad_left,
            "pad_top": self.pad_top,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "SpatialTransform":
        return cls(
            mode=validate_preprocess_mode(str(value["mode"])),
            source_width=int(value["source_width"]),
            source_height=int(value["source_height"]),
            target_size=int(value["target_size"]),
            resized_width=int(value["resized_width"]),
            resized_height=int(value["resized_height"]),
            pad_left=int(value["pad_left"]),
            pad_top=int(value["pad_top"]),
        )

    def normalized_box_from_xywh(self, x: float, y: float, w: float, h: float):
        """Convert a source-coordinate COCO box to SAM3 normalized cxcywh."""
        scale_x = self.resized_width / float(self.source_width)
        scale_y = self.resized_height / float(self.source_height)
        cx = (float(x) + float(w) / 2.0) * scale_x + self.pad_left
        cy = (float(y) + float(h) / 2.0) * scale_y + self.pad_top
        return (
            cx / self.target_size,
            cy / self.target_size,
            float(w) * scale_x / self.target_size,
            float(h) * scale_y / self.target_size,
        )


def build_spatial_transform(
    source_width: int,
    source_height: int,
    target_size: int,
    mode: str = "stretch",
) -> SpatialTransform:
    """Create deterministic square-input geometry for an image."""
    mode = validate_preprocess_mode(mode)
    source_width = int(source_width)
    source_height = int(source_height)
    target_size = int(target_size)
    if source_width <= 0 or source_height <= 0 or target_size <= 0:
        raise ValueError("source dimensions and target_size must be positive")

    if mode == "stretch":
        resized_width = target_size
        resized_height = target_size
        pad_left = 0
        pad_top = 0
    else:
        scale = min(target_size / source_width, target_size / source_height)
        resized_width = min(target_size, max(1, int(round(source_width * scale))))
        resized_height = min(target_size, max(1, int(round(source_height * scale))))
        pad_left = (target_size - resized_width) // 2
        pad_top = (target_size - resized_height) // 2

    return SpatialTransform(
        mode=mode,
        source_width=source_width,
        source_height=source_height,
        target_size=target_size,
        resized_width=resized_width,
        resized_height=resized_height,
        pad_left=pad_left,
        pad_top=pad_top,
    )


def preprocess_pil_image(
    image: PILImage.Image,
    geometry: SpatialTransform,
    resample=PILImage.BILINEAR,
    fill=(0, 0, 0),
) -> PILImage.Image:
    """Resize an image to its SAM3 square input according to ``geometry``."""
    if image.size != (geometry.source_width, geometry.source_height):
        raise ValueError(
            f"Image size {image.size} does not match geometry source size "
            f"{geometry.source_width}x{geometry.source_height}"
        )
    resized = image.resize((geometry.resized_width, geometry.resized_height), resample)
    if geometry.mode == "stretch":
        return resized

    canvas = PILImage.new(image.mode, (geometry.target_size, geometry.target_size), fill)
    canvas.paste(resized, (geometry.pad_left, geometry.pad_top))
    return canvas


def preprocess_binary_mask(mask: np.ndarray, geometry: SpatialTransform) -> np.ndarray:
    """Nearest-neighbour resize and, for letterbox, zero-pad a binary mask."""
    mask = np.asarray(mask, dtype=bool)
    expected_shape = (geometry.source_height, geometry.source_width)
    if mask.shape != expected_shape:
        raise ValueError(f"Mask shape {mask.shape} does not match geometry source shape {expected_shape}")
    resized = np.asarray(
        PILImage.fromarray(mask.astype(np.uint8) * 255).resize(
            (geometry.resized_width, geometry.resized_height), PILImage.NEAREST
        )
    ) > 0
    if geometry.mode == "stretch":
        return resized

    canvas = np.zeros((geometry.target_size, geometry.target_size), dtype=bool)
    y0, x0 = geometry.pad_top, geometry.pad_left
    canvas[y0 : y0 + geometry.resized_height, x0 : x0 + geometry.resized_width] = resized
    return canvas


def valid_content_mask(geometry: SpatialTransform) -> np.ndarray:
    """True only where the original image has content (not letterbox padding)."""
    valid = np.zeros((geometry.target_size, geometry.target_size), dtype=bool)
    y0, x0 = geometry.pad_top, geometry.pad_left
    valid[y0 : y0 + geometry.resized_height, x0 : x0 + geometry.resized_width] = True
    return valid

"""Geometric helpers for pose-based activity recognition."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def angle_between(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
) -> float:
    """
    Compute the angle at point *b* formed by segments b->a and b->c.

    Returns angle in degrees in [0, 180].
    """
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0

    cos_angle = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(math.degrees(math.acos(cos_angle)))


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance between two 2D points."""
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def normalize_keypoints(
    keypoints: np.ndarray,
    bbox: tuple[float, float, float, float],
) -> np.ndarray:
    """
    Normalize keypoint coordinates relative to a bounding box.

    Args:
        keypoints: Array of shape (N, 2) or (N, 3) with x, y [, confidence].
        bbox: Bounding box (x1, y1, x2, y2).

    Returns:
        Normalized keypoints with x, y in [0, 1] relative to bbox.
    """
    x1, y1, x2, y2 = bbox
    width = max(x2 - x1, 1e-6)
    height = max(y2 - y1, 1e-6)

    normalized = keypoints.copy()
    normalized[:, 0] = (keypoints[:, 0] - x1) / width
    normalized[:, 1] = (keypoints[:, 1] - y1) / height
    return normalized

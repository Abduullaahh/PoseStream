"""Abstract base class for pose estimators."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.models.schemas import PoseResult


class BasePoseEstimator(ABC):
    """Interface for pose estimation backends."""

    @abstractmethod
    def estimate(self, frame: np.ndarray, bbox: tuple[float, float, float, float] | None = None) -> PoseResult | None:
        """Estimate pose for a person in the frame, optionally cropped to bbox."""

    @abstractmethod
    def warmup(self) -> None:
        """Warm up the pose model."""

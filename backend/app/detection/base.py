"""Abstract base class for person detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.models.schemas import Detection


class BaseDetector(ABC):
    """Interface for person detection backends."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect persons in a BGR frame and return detection list."""

    @abstractmethod
    def warmup(self) -> None:
        """Run a dummy inference to load weights and warm up the model."""

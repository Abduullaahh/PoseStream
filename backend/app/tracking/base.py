"""Abstract base class for multi-object trackers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.models.schemas import Track


class BaseTracker(ABC):
    """Interface for person tracking backends."""

    @abstractmethod
    def update(self, frame: np.ndarray) -> list[Track]:
        """Run detection + tracking on a frame and return active tracks."""

    @abstractmethod
    def reset(self) -> None:
        """Reset tracker state (e.g. on new video stream)."""

    @abstractmethod
    def warmup(self) -> None:
        """Warm up the underlying detection/tracking model."""

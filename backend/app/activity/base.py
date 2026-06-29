"""Abstract base class for activity recognizers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.models.schemas import ActivityResult, PoseResult


class BaseActivityRecognizer(ABC):
    """Interface for activity recognition backends."""

    @abstractmethod
    def recognize(
        self,
        track_id: int,
        pose_history: list[PoseResult],
        *,
        smile_confidence: float = 0.0,
    ) -> ActivityResult:
        """Recognize activity from a temporal window of pose results."""

    @abstractmethod
    def reset(self, track_id: int | None = None) -> None:
        """Reset state for one track or all tracks."""

    @property
    @abstractmethod
    def supported_labels(self) -> list[str]:
        """Return list of activity labels this recognizer can output."""

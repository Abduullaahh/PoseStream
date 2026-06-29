"""Shared data models for detection, tracking, pose, and activity."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def as_xywh(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.width, self.height)


class Detection(BaseModel):
    """Single person detection result."""

    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int = 0
    class_name: str = "person"


class Track(BaseModel):
    """Tracked person with persistent ID."""

    track_id: int
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    class_name: str = "person"


class Keypoint(BaseModel):
    """Single body keypoint."""

    x: float
    y: float
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    name: Optional[str] = None


class PoseResult(BaseModel):
    """Pose estimation output for one person."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    keypoints: list[Keypoint]
    bbox: Optional[BoundingBox] = None
    track_id: Optional[int] = None

    def to_numpy(self) -> np.ndarray:
        """Return keypoints as (N, 3) array of x, y, confidence."""
        return np.array(
            [[kp.x, kp.y, kp.confidence] for kp in self.keypoints],
            dtype=np.float32,
        )


class ActivityResult(BaseModel):
    """Recognized activity for a tracked person."""

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    track_id: Optional[int] = None
    all_scores: Optional[dict[str, float]] = None


class PersonResult(BaseModel):
    """Complete per-person inference result sent to the client."""

    track_id: int
    bbox: BoundingBox
    detection_confidence: float
    activity: str
    activity_confidence: float
    activity_description: str = ""
    keypoints: Optional[list[Keypoint]] = None


class FrameResult(BaseModel):
    """Full inference result for one processed frame."""

    frame_id: int
    persons: list[PersonResult]
    fps: Optional[float] = None
    processing_ms: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

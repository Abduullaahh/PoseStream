"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import torch
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_device(value: str) -> str:
    """Resolve device string, falling back to CPU when CUDA is unavailable."""
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return value


class Settings(BaseSettings):
    """Central configuration for PoseStream."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Server
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # Device
    device: str = "auto"

    # Detection
    detection_model: str = "yolo11n.pt"
    detection_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    detection_iou: float = Field(default=0.45, ge=0.0, le=1.0)
    detection_input_size: int = Field(default=640, ge=320, le=1280)

    # Tracking
    tracker: str = "bytetrack.yaml"
    track_buffer: int = Field(default=30, ge=1)

    # Pose
    pose_backend: Literal["mediapipe", "yolo_pose"] = "yolo_pose"
    pose_model: str = "yolo11n-pose.pt"
    pose_confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    # Activity
    activity_backend: Literal["heuristic", "temporal_nn"] = "heuristic"
    activity_history_frames: int = Field(default=30, ge=5, le=120)
    activity_confidence_threshold: float = Field(default=0.3, ge=0.0, le=1.0)

    # Pipeline
    max_persons: int = Field(default=10, ge=1, le=50)
    frame_downscale_width: int = Field(default=640, ge=320, le=1920)

    @field_validator("device", mode="after")
    @classmethod
    def validate_device(cls, value: str) -> str:
        return _resolve_device(value)

    @property
    def resolved_device(self) -> str:
        return _resolve_device(self.device)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()

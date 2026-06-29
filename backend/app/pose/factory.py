"""Factory for creating pose estimator instances."""

from __future__ import annotations

from app.config import Settings, get_settings
from app.pose.base import BasePoseEstimator
from app.pose.yolo_pose import YOLOPoseEstimator
from app.utils.logging import get_logger

logger = get_logger(__name__)


def create_pose_estimator(settings: Settings | None = None) -> BasePoseEstimator:
    """Create a pose estimator based on configuration."""
    settings = settings or get_settings()

    if settings.pose_backend == "mediapipe":
        try:
            from app.pose.mediapipe_pose import MediaPipePoseEstimator

            logger.info("Using MediaPipe pose backend")
            return MediaPipePoseEstimator()
        except ImportError:
            logger.warning(
                "MediaPipe unavailable, falling back to YOLO pose backend"
            )

    logger.info("Using YOLO pose backend")
    return YOLOPoseEstimator(settings)

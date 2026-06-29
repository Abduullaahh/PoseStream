"""MediaPipe BlazePose estimator (optional, may not be available on Python 3.13)."""

from __future__ import annotations

import numpy as np

from app.models.schemas import Keypoint, PoseResult
from app.pose.base import BasePoseEstimator
from app.utils.logging import get_logger

logger = get_logger(__name__)

# MediaPipe Pose 33 landmark names (subset used for activity)
MP_LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]


class MediaPipePoseEstimator(BasePoseEstimator):
    """Pose estimation using MediaPipe BlazePose."""

    def __init__(self) -> None:
        self._pose = None
        self._mp = None

    def _ensure_loaded(self) -> None:
        if self._pose is not None:
            return
        try:
            import mediapipe as mp  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "MediaPipe is not installed. Install mediapipe or set POSE_BACKEND=yolo_pose."
            ) from exc

        self._mp = mp
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        logger.info("MediaPipe pose model loaded")

    def warmup(self) -> None:
        self._ensure_loaded()
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb = dummy[:, :, ::-1]
        self._pose.process(rgb)
        logger.info("MediaPipe pose model warmed up")

    def estimate(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> PoseResult | None:
        self._ensure_loaded()
        infer_frame = frame
        if bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            infer_frame = frame[y1:y2, x1:x2]

        rgb = infer_frame[:, :, ::-1]
        results = self._pose.process(rgb)

        if not results.pose_landmarks:
            return None

        h, w = infer_frame.shape[:2]
        offset_x = bbox[0] if bbox else 0.0
        offset_y = bbox[1] if bbox else 0.0

        keypoints = [
            Keypoint(
                x=lm.x * w + offset_x,
                y=lm.y * h + offset_y,
                confidence=lm.visibility,
                name=MP_LANDMARK_NAMES[i] if i < len(MP_LANDMARK_NAMES) else None,
            )
            for i, lm in enumerate(results.pose_landmarks.landmark)
        ]

        return PoseResult(keypoints=keypoints)

"""YOLO11-pose estimator via Ultralytics."""

from __future__ import annotations

import numpy as np
from ultralytics import YOLO

from app.config import Settings, get_settings
from app.models.schemas import BoundingBox, Keypoint, PoseResult
from app.pose.base import BasePoseEstimator
from app.utils.logging import get_logger

logger = get_logger(__name__)

# COCO 17 keypoint names used by YOLO pose
COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


class YOLOPoseEstimator(BasePoseEstimator):
    """Pose estimation using YOLO11-pose."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model: YOLO | None = None

    def _ensure_loaded(self) -> YOLO:
        if self._model is None:
            logger.info(
                "Loading pose model %s on %s",
                self._settings.pose_model,
                self._settings.resolved_device,
            )
            self._model = YOLO(self._settings.pose_model)
        return self._model

    def warmup(self) -> None:
        model = self._ensure_loaded()
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        model.predict(dummy, verbose=False, device=self._settings.resolved_device)
        logger.info("YOLO pose model warmed up")

    def estimate(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> PoseResult | None:
        model = self._ensure_loaded()

        # Crop to bbox with padding if provided
        infer_frame = frame
        offset_x, offset_y = 0.0, 0.0
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            pad_w = (x2 - x1) * 0.15
            pad_h = (y2 - y1) * 0.2
            h, w = frame.shape[:2]
            cx1 = max(0, int(x1 - pad_w))
            cy1 = max(0, int(y1 - pad_h))
            cx2 = min(w, int(x2 + pad_w))
            cy2 = min(h, int(y2 + pad_h))
            infer_frame = frame[cy1:cy2, cx1:cx2]
            offset_x, offset_y = float(cx1), float(cy1)

        results = model.predict(
            infer_frame,
            conf=self._settings.pose_confidence,
            verbose=False,
            device=self._settings.resolved_device,
        )

        if not results or results[0].keypoints is None:
            return None

        result = results[0]
        if len(result.keypoints) == 0:
            return None

        # Pick the highest-confidence detection
        best_idx = 0
        if result.boxes is not None and len(result.boxes) > 1:
            confs = [float(b.conf[0]) for b in result.boxes]
            best_idx = int(np.argmax(confs))

        kpts_data = result.keypoints[best_idx].data[0].cpu().numpy()  # (17, 3)
        if len(kpts_data) == 0:
            return None

        keypoints = [
            Keypoint(
                x=float(kpts_data[i, 0]) + offset_x,
                y=float(kpts_data[i, 1]) + offset_y,
                confidence=float(kpts_data[i, 2]),
                name=COCO_KEYPOINT_NAMES[i] if i < len(COCO_KEYPOINT_NAMES) else None,
            )
            for i in range(len(kpts_data))
        ]

        result_bbox = None
        if bbox is not None:
            result_bbox = BoundingBox(x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3])

        return PoseResult(keypoints=keypoints, bbox=result_bbox)

"""Lightweight facial expression detection for close-up webcam views."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.models.schemas import BoundingBox, PoseResult
from app.utils.logging import get_logger

logger = get_logger(__name__)

# COCO indices
NOSE = 0
L_EYE, R_EYE = 1, 2


class ExpressionDetector:
    """Detect smiles from a face crop using OpenCV Haar cascades."""

    def __init__(self) -> None:
        cascade_dir = Path(cv2.data.haarcascades)
        face_path = cascade_dir / "haarcascade_frontalface_default.xml"
        smile_path = cascade_dir / "haarcascade_smile.xml"
        self._face_cascade = cv2.CascadeClassifier(str(face_path))
        self._smile_cascade = cv2.CascadeClassifier(str(smile_path))
        if self._face_cascade.empty() or self._smile_cascade.empty():
            logger.warning("OpenCV Haar cascades failed to load; smile detection disabled")

    def smile_confidence(
        self,
        frame: np.ndarray,
        bbox: BoundingBox,
        pose: PoseResult | None = None,
    ) -> float:
        """
        Return smile confidence in [0, 1].

        Uses pose keypoints to locate the face when available, otherwise the
        upper third of the person bounding box.
        """
        if self._face_cascade.empty() or self._smile_cascade.empty():
            return 0.0

        h, w = frame.shape[:2]
        crop = self._face_crop(frame, bbox, pose, w, h)
        if crop is None or crop.size == 0:
            return 0.0

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
        )
        if len(faces) == 0:
            return 0.0

        best = 0.0
        for fx, fy, fw, fh in faces:
            roi = gray[fy : fy + fh, fx : fx + fw]
            # Smile cascade works on lower half of the face
            mouth_roi = roi[int(fh * 0.45) :, :]
            if mouth_roi.size == 0:
                continue
            smiles = self._smile_cascade.detectMultiScale(
                mouth_roi, scaleFactor=1.7, minNeighbors=18, minSize=(20, 20)
            )
            if len(smiles) > 0:
                # Larger smile box relative to face => higher confidence
                sx, _sy, sw, sh = smiles[0]
                ratio = (sw * sh) / max(fw * fh, 1)
                best = max(best, min(0.55 + ratio * 4.0, 0.92))

        return best

    def _face_crop(
        self,
        frame: np.ndarray,
        bbox: BoundingBox,
        pose: PoseResult | None,
        frame_w: int,
        frame_h: int,
    ) -> np.ndarray | None:
        if pose and len(pose.keypoints) > 2:
            nose = pose.keypoints[NOSE]
            le = pose.keypoints[L_EYE]
            re = pose.keypoints[R_EYE]
            if nose.confidence > 0.2 and le.confidence > 0.2 and re.confidence > 0.2:
                cx = (le.x + re.x + nose.x) / 3
                cy = (le.y + re.y + nose.y) / 3
                eye_span = abs(re.x - le.x)
                half = max(int(eye_span * 1.6), 50)
                x1 = max(0, int(cx - half))
                y1 = max(0, int(cy - half))
                x2 = min(frame_w, int(cx + half))
                y2 = min(frame_h, int(cy + half))
                if x2 > x1 and y2 > y1:
                    return frame[y1:y2, x1:x2]

        # Fallback: upper 45% of person bbox
        bw = bbox.x2 - bbox.x1
        bh = bbox.y2 - bbox.y1
        x1 = max(0, int(bbox.x1 - bw * 0.05))
        y1 = max(0, int(bbox.y1 - bh * 0.05))
        x2 = min(frame_w, int(bbox.x2 + bw * 0.05))
        y2 = min(frame_h, int(bbox.y1 + bh * 0.5))
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]

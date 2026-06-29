"""Tests for facial expression detection."""

import numpy as np

from app.activity.expression import ExpressionDetector
from app.models.schemas import BoundingBox, Keypoint, PoseResult


def test_smile_detector_returns_float() -> None:
    detector = ExpressionDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = BoundingBox(x1=200, y1=80, x2=440, y2=400)
    conf = detector.smile_confidence(frame, bbox, pose=None)
    assert 0.0 <= conf <= 1.0


def test_face_crop_from_pose_keypoints() -> None:
    detector = ExpressionDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    kps = [Keypoint(x=0, y=0, confidence=0.0)] * 17
    kps[0] = Keypoint(x=320, y=120, confidence=0.9)
    kps[1] = Keypoint(x=290, y=110, confidence=0.9)
    kps[2] = Keypoint(x=350, y=110, confidence=0.9)
    pose = PoseResult(keypoints=kps)
    bbox = BoundingBox(x1=200, y1=80, x2=440, y2=400)
    crop = detector._face_crop(frame, bbox, pose, 640, 480)
    assert crop is not None
    assert crop.size > 0

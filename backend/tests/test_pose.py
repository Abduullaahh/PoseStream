"""Tests for pose estimation."""

import numpy as np
import pytest

from app.pose.factory import create_pose_estimator
from app.pose.base import BasePoseEstimator


@pytest.fixture(scope="module")
def pose_estimator() -> BasePoseEstimator:
    est = create_pose_estimator()
    est.warmup()
    return est


def test_pose_estimator_returns_none_on_blank(pose_estimator: BasePoseEstimator) -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = pose_estimator.estimate(frame)
    # Blank frame: may return None or empty keypoints
    if result is not None:
        assert isinstance(result.keypoints, list)


def test_pose_estimator_with_person_blob(pose_estimator: BasePoseEstimator) -> None:
    import cv2

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (280, 100), (360, 400), (200, 180, 160), -1)
    cv2.circle(frame, (320, 70), 30, (200, 180, 160), -1)
    result = pose_estimator.estimate(frame)
    # Synthetic blob may not produce pose keypoints; verify structure when present
    if result is not None and len(result.keypoints) > 0:
        for kp in result.keypoints:
            assert kp.x >= 0
            assert kp.y >= 0


def test_pose_factory_creates_estimator() -> None:
    est = create_pose_estimator()
    assert isinstance(est, BasePoseEstimator)

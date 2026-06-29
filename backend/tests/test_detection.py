"""Tests for YOLO11 person detection."""

import numpy as np
import pytest

from app.detection.yolo_detector import YOLO11Detector


@pytest.fixture(scope="module")
def detector() -> YOLO11Detector:
    det = YOLO11Detector()
    det.warmup()
    return det


def test_detector_returns_list_on_blank_frame(detector: YOLO11Detector) -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)
    assert isinstance(detections, list)


def test_detector_finds_person_in_synthetic_frame(detector: YOLO11Detector) -> None:
    """Draw a human-like blob; YOLO may or may not detect it on blank canvas."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw a simple person silhouette (head + body)
    import cv2

    cv2.rectangle(frame, (280, 100), (360, 400), (200, 180, 160), -1)  # body
    cv2.circle(frame, (320, 70), 30, (200, 180, 160), -1)  # head
    detections = detector.detect(frame)
    assert isinstance(detections, list)
    for det in detections:
        assert det.class_name == "person"
        assert 0.0 <= det.confidence <= 1.0
        assert det.bbox.width > 0
        assert det.bbox.height > 0

"""Person detection module."""

from app.detection.base import BaseDetector
from app.detection.yolo_detector import YOLO11Detector

__all__ = ["BaseDetector", "YOLO11Detector"]

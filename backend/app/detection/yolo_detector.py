"""YOLO11 person detector via Ultralytics."""

from __future__ import annotations

import numpy as np
from ultralytics import YOLO

from app.config import Settings, get_settings
from app.detection.base import BaseDetector
from app.models.schemas import BoundingBox, Detection
from app.utils.logging import get_logger

logger = get_logger(__name__)

PERSON_CLASS_ID = 0


class YOLO11Detector(BaseDetector):
    """Person detector using YOLO11 from Ultralytics."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model: YOLO | None = None
        self._loaded = False

    def _ensure_loaded(self) -> YOLO:
        if self._model is None:
            logger.info(
                "Loading detection model %s on %s",
                self._settings.detection_model,
                self._settings.resolved_device,
            )
            self._model = YOLO(self._settings.detection_model)
            self._loaded = True
        return self._model

    def warmup(self) -> None:
        model = self._ensure_loaded()
        dummy = np.zeros(
            (self._settings.detection_input_size, self._settings.detection_input_size, 3),
            dtype=np.uint8,
        )
        model.predict(
            dummy,
            conf=self._settings.detection_confidence,
            iou=self._settings.detection_iou,
            classes=[PERSON_CLASS_ID],
            verbose=False,
            device=self._settings.resolved_device,
        )
        logger.info("Detection model warmed up")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        model = self._ensure_loaded()
        results = model.predict(
            frame,
            conf=self._settings.detection_confidence,
            iou=self._settings.detection_iou,
            classes=[PERSON_CLASS_ID],
            verbose=False,
            device=self._settings.resolved_device,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return detections

        for box in result.boxes:
            cls_id = int(box.cls[0])
            if cls_id != PERSON_CLASS_ID:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            detections.append(
                Detection(
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=conf,
                    class_id=cls_id,
                    class_name="person",
                )
            )

        return detections[: self._settings.max_persons]

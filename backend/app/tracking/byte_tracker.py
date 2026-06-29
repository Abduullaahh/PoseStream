"""ByteTrack tracker via Ultralytics YOLO track API."""

from __future__ import annotations

import numpy as np
from ultralytics import YOLO

from app.config import Settings, get_settings
from app.models.schemas import BoundingBox, Track
from app.tracking.base import BaseTracker
from app.utils.logging import get_logger

logger = get_logger(__name__)

PERSON_CLASS_ID = 0


class ByteTrackTracker(BaseTracker):
    """Person tracker using YOLO11 + ByteTrack from Ultralytics."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model: YOLO | None = None

    def _ensure_loaded(self) -> YOLO:
        if self._model is None:
            logger.info(
                "Loading tracking model %s on %s",
                self._settings.detection_model,
                self._settings.resolved_device,
            )
            self._model = YOLO(self._settings.detection_model)
        return self._model

    def warmup(self) -> None:
        model = self._ensure_loaded()
        dummy = np.zeros(
            (self._settings.detection_input_size, self._settings.detection_input_size, 3),
            dtype=np.uint8,
        )
        model.track(
            dummy,
            persist=True,
            tracker=self._settings.tracker,
            conf=self._settings.detection_confidence,
            iou=self._settings.detection_iou,
            classes=[PERSON_CLASS_ID],
            verbose=False,
            device=self._settings.resolved_device,
        )
        logger.info("Tracking model warmed up")

    def reset(self) -> None:
        """Reset tracker by reloading the model (clears ByteTrack state)."""
        self._model = None
        logger.debug("Tracker reset")

    def update(self, frame: np.ndarray) -> list[Track]:
        model = self._ensure_loaded()
        results = model.track(
            frame,
            persist=True,
            tracker=self._settings.tracker,
            conf=self._settings.detection_confidence,
            iou=self._settings.detection_iou,
            classes=[PERSON_CLASS_ID],
            verbose=False,
            device=self._settings.resolved_device,
        )

        tracks: list[Track] = []
        if not results:
            return tracks

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return tracks

        for box in result.boxes:
            if box.id is None:
                continue
            track_id = int(box.id[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            tracks.append(
                Track(
                    track_id=track_id,
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=conf,
                    class_name="person",
                )
            )

        return tracks[: self._settings.max_persons]

"""Stub for a trainable temporal neural network activity recognizer."""

from __future__ import annotations

from app.activity.base import BaseActivityRecognizer
from app.activity.labels import ACTIVITY_LABELS
from app.models.schemas import ActivityResult, PoseResult
from app.utils.logging import get_logger

logger = get_logger(__name__)


class TemporalNNRecognizer(BaseActivityRecognizer):
    """
    Placeholder for an LSTM/1D-CNN activity classifier.

    Load a trained checkpoint via ACTIVITY_MODEL_PATH env var when available.
    Falls back to 'unknown' until a model is trained and deployed.
    """

    def __init__(self, model_path: str | None = None) -> None:
        self._model_path = model_path
        self._model = None
        if model_path:
            self._load_model(model_path)

    def _load_model(self, path: str) -> None:
        logger.warning(
            "TemporalNNRecognizer: model loading not yet implemented (path=%s). "
            "Use ACTIVITY_BACKEND=heuristic for now.",
            path,
        )

    @property
    def supported_labels(self) -> list[str]:
        return ACTIVITY_LABELS

    def reset(self, track_id: int | None = None) -> None:
        pass

    def recognize(
        self,
        track_id: int,
        pose_history: list[PoseResult],
        *,
        smile_confidence: float = 0.0,
    ) -> ActivityResult:
        if self._model is None:
            return ActivityResult(label="unknown", confidence=0.0, track_id=track_id)
        # Future: convert pose_history to tensor, run inference
        raise NotImplementedError("TemporalNNRecognizer inference not yet implemented")

"""Factory for creating activity recognizer instances."""

from __future__ import annotations

from app.activity.base import BaseActivityRecognizer
from app.activity.heuristic import HeuristicRecognizer
from app.activity.temporal_nn import TemporalNNRecognizer
from app.config import Settings, get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


def create_activity_recognizer(settings: Settings | None = None) -> BaseActivityRecognizer:
    """Create an activity recognizer based on configuration."""
    settings = settings or get_settings()

    if settings.activity_backend == "temporal_nn":
        logger.info("Using TemporalNN activity backend (stub)")
        return TemporalNNRecognizer()

    logger.info("Using heuristic activity backend")
    return HeuristicRecognizer()

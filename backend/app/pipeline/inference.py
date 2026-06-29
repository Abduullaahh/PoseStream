"""Main inference pipeline orchestrating detect -> track -> pose -> activity."""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from app.activity.descriptions import describe_activity
from app.activity.expression import ExpressionDetector
from app.activity.factory import create_activity_recognizer
from app.activity.track_state import TrackState
from app.config import Settings, get_settings
from app.models.schemas import FrameResult, PersonResult
from app.pose.factory import create_pose_estimator
from app.tracking.byte_tracker import ByteTrackTracker
from app.utils.logging import get_logger

logger = get_logger(__name__)


class InferencePipeline:
    """
    End-to-end PoseStream inference pipeline.

    detect/track -> pose estimate per person -> activity recognize per track.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._tracker = ByteTrackTracker(self._settings)
        self._pose_estimator = create_pose_estimator(self._settings)
        self._activity_recognizer = create_activity_recognizer(self._settings)
        self._expression_detector = ExpressionDetector()
        self._track_states: dict[int, TrackState] = {}
        self._frame_count = 0
        self._last_fps: float = 0.0
        self._fps_window: list[float] = []
        self._warmed_up = False

    def warmup(self) -> None:
        """Warm up all models with dummy inference."""
        logger.info("Warming up inference pipeline...")
        self._tracker.warmup()
        self._pose_estimator.warmup()
        self._warmed_up = True
        logger.info("Pipeline warmup complete")

    def reset(self) -> None:
        """Reset tracker and all per-track state."""
        self._tracker.reset()
        self._activity_recognizer.reset()
        self._track_states.clear()
        self._frame_count = 0
        logger.debug("Pipeline reset")

    def _downscale(self, frame: np.ndarray) -> np.ndarray:
        """Downscale frame to configured width while preserving aspect ratio."""
        target_w = self._settings.frame_downscale_width
        h, w = frame.shape[:2]
        if w <= target_w:
            return frame
        scale = target_w / w
        new_h = int(h * scale)
        return cv2.resize(frame, (target_w, new_h), interpolation=cv2.INTER_LINEAR)

    def process(self, frame: np.ndarray, frame_id: Optional[int] = None) -> FrameResult:
        """
        Process one BGR frame through the full pipeline.

        Returns a FrameResult with per-person activity, bbox, and confidence.
        """
        t0 = time.perf_counter()
        self._frame_count += 1
        fid = frame_id if frame_id is not None else self._frame_count

        scaled = self._downscale(frame)
        tracks = self._tracker.update(scaled)

        active_ids: set[int] = set()
        persons: list[PersonResult] = []

        for track in tracks:
            active_ids.add(track.track_id)
            bbox_tuple = track.bbox.as_tuple()

            # Get or create track state
            if track.track_id not in self._track_states:
                self._track_states[track.track_id] = TrackState(
                    track_id=track.track_id,
                    max_frames=self._settings.activity_history_frames,
                )
            state = self._track_states[track.track_id]

            # Pose estimation on person crop
            pose = self._pose_estimator.estimate(scaled, bbox=bbox_tuple)
            if pose is not None:
                pose.track_id = track.track_id
                state.add_pose(pose)

            # Activity recognition from pose history (+ optional smile signal)
            smile_conf = 0.0
            if pose is not None:
                smile_conf = self._expression_detector.smile_confidence(
                    scaled, track.bbox, pose
                )

            activity = self._activity_recognizer.recognize(
                track.track_id,
                state.get_pose_list(),
                smile_confidence=smile_conf,
            )
            state.last_activity = activity

            persons.append(
                PersonResult(
                    track_id=track.track_id,
                    bbox=track.bbox,
                    detection_confidence=track.confidence,
                    activity=activity.label,
                    activity_confidence=activity.confidence,
                    activity_description=describe_activity(activity.label),
                    keypoints=pose.keypoints if pose else None,
                )
            )

        # Mark missed tracks and prune stale ones
        for tid, state in list(self._track_states.items()):
            if tid not in active_ids:
                state.mark_missed()
                if state.is_stale:
                    del self._track_states[tid]
                    self._activity_recognizer.reset(tid)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0
        self._fps_window.append(fps)
        if len(self._fps_window) > 30:
            self._fps_window.pop(0)
        self._last_fps = sum(self._fps_window) / len(self._fps_window)

        return FrameResult(
            frame_id=fid,
            persons=persons,
            fps=round(self._last_fps, 1),
            processing_ms=round(elapsed_ms, 1),
        )

    @property
    def last_fps(self) -> float:
        return self._last_fps

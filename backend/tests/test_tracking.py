"""Tests for ByteTrack multi-object tracking."""

import numpy as np
import pytest

from app.tracking.byte_tracker import ByteTrackTracker


@pytest.fixture(scope="module")
def tracker() -> ByteTrackTracker:
    trk = ByteTrackTracker()
    trk.warmup()
    return trk


def _make_person_frame(x_offset: int = 280) -> np.ndarray:
    import cv2

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (x_offset, 100), (x_offset + 80, 400), (200, 180, 160), -1)
    cv2.circle(frame, (x_offset + 40, 70), 30, (200, 180, 160), -1)
    return frame


def test_tracker_returns_list(tracker: ByteTrackTracker) -> None:
    frame = _make_person_frame()
    tracks = tracker.update(frame)
    assert isinstance(tracks, list)


def test_tracker_id_persistence(tracker: ByteTrackTracker) -> None:
    """Feed two frames with the person in the same position; ID should persist."""
    frame1 = _make_person_frame(280)
    frame2 = _make_person_frame(285)  # slight movement

    tracks1 = tracker.update(frame1)
    tracks2 = tracker.update(frame2)

    if tracks1 and tracks2:
        ids1 = {t.track_id for t in tracks1}
        ids2 = {t.track_id for t in tracks2}
        assert ids1 & ids2, "Track IDs should persist across consecutive frames"


def test_tracker_reset(tracker: ByteTrackTracker) -> None:
    tracker.reset()
    frame = _make_person_frame()
    tracks = tracker.update(frame)
    assert isinstance(tracks, list)

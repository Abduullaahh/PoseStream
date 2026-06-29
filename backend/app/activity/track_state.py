"""Per-track temporal state for activity recognition."""

from __future__ import annotations

from collections import deque

from app.models.schemas import ActivityResult, PoseResult


class TrackState:
    """Maintains rolling pose history and last activity for one tracked person."""

    def __init__(self, track_id: int, max_frames: int = 30) -> None:
        self.track_id = track_id
        self.max_frames = max_frames
        self.pose_history: deque[PoseResult] = deque(maxlen=max_frames)
        self.last_activity: ActivityResult | None = None
        self.missed_frames: int = 0

    def add_pose(self, pose: PoseResult) -> None:
        self.pose_history.append(pose)
        self.missed_frames = 0

    def mark_missed(self) -> None:
        self.missed_frames += 1

    @property
    def is_stale(self) -> bool:
        return self.missed_frames > self.max_frames

    def get_pose_list(self) -> list[PoseResult]:
        return list(self.pose_history)

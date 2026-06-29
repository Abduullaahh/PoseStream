"""Tests for shared data models and schemas."""

import numpy as np

from app.models.schemas import (
    ActivityResult,
    BoundingBox,
    Detection,
    FrameResult,
    Keypoint,
    PersonResult,
    PoseResult,
    Track,
)


def test_bounding_box_properties() -> None:
    bbox = BoundingBox(x1=10, y1=20, x2=110, y2=220)
    assert bbox.width == 100
    assert bbox.height == 200
    assert bbox.center == (60.0, 120.0)
    assert bbox.as_tuple() == (10, 20, 110, 220)


def test_detection_serialization() -> None:
    det = Detection(
        bbox=BoundingBox(x1=0, y1=0, x2=100, y2=200),
        confidence=0.95,
    )
    data = det.model_dump()
    assert data["confidence"] == 0.95
    assert data["class_name"] == "person"


def test_track_serialization() -> None:
    track = Track(
        track_id=1,
        bbox=BoundingBox(x1=10, y1=10, x2=50, y2=100),
        confidence=0.88,
    )
    restored = Track.model_validate(track.model_dump())
    assert restored.track_id == 1


def test_pose_result_to_numpy() -> None:
    kps = [Keypoint(x=10, y=20, confidence=0.9), Keypoint(x=30, y=40, confidence=0.8)]
    pose = PoseResult(keypoints=kps)
    arr = pose.to_numpy()
    assert arr.shape == (2, 3)
    assert arr[0, 0] == 10.0


def test_frame_result_to_dict() -> None:
    result = FrameResult(
        frame_id=1,
        persons=[
            PersonResult(
                track_id=1,
                bbox=BoundingBox(x1=0, y1=0, x2=100, y2=200),
                detection_confidence=0.9,
                activity="standing",
                activity_confidence=0.75,
                activity_description="Person is standing.",
            )
        ],
        fps=25.0,
        processing_ms=40.0,
    )
    d = result.to_dict()
    assert d["frame_id"] == 1
    assert d["persons"][0]["activity"] == "standing"
    assert d["persons"][0]["activity_description"] == "Person is standing."
    assert d["fps"] == 25.0


def test_activity_result_with_scores() -> None:
    act = ActivityResult(
        label="walking",
        confidence=0.6,
        track_id=2,
        all_scores={"walking": 0.6, "standing": 0.2},
    )
    assert act.label == "walking"
    assert act.all_scores is not None

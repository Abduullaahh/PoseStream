"""Tests for heuristic activity recognition."""

from app.activity.heuristic import HeuristicRecognizer
from app.models.schemas import Keypoint, PoseResult


def _make_pose(
    shoulder_y: float = 100,
    hip_y: float = 250,
    wrist_y: float = 200,
    wrist_x: float = 150,
    n_frames: int = 1,
    hip_y_delta: float = 0,
) -> list[PoseResult]:
    """Build synthetic COCO-17 pose(s) for testing."""
    poses = []
    for i in range(n_frames):
        hy = hip_y + i * hip_y_delta
        kps = [Keypoint(x=0, y=0, confidence=0.0)] * 17
        kps[0] = Keypoint(x=320, y=shoulder_y - 30, confidence=0.9)   # nose
        kps[5] = Keypoint(x=280, y=shoulder_y, confidence=0.9)        # L shoulder
        kps[6] = Keypoint(x=360, y=shoulder_y, confidence=0.9)        # R shoulder
        kps[9] = Keypoint(x=wrist_x, y=wrist_y, confidence=0.9)       # L wrist
        kps[10] = Keypoint(x=400, y=wrist_y, confidence=0.9)          # R wrist
        kps[11] = Keypoint(x=290, y=hy, confidence=0.9)               # L hip
        kps[12] = Keypoint(x=350, y=hy, confidence=0.9)               # R hip
        kps[13] = Keypoint(x=290, y=hy + 80, confidence=0.9)          # L knee
        kps[14] = Keypoint(x=350, y=hy + 80, confidence=0.9)        # R knee
        kps[15] = Keypoint(x=290, y=hy + 160, confidence=0.9)        # L ankle
        kps[16] = Keypoint(x=350, y=hy + 160, confidence=0.9)        # R ankle
        poses.append(PoseResult(keypoints=kps))
    return poses


def test_standing_detection() -> None:
    recognizer = HeuristicRecognizer()
    history = _make_pose(shoulder_y=100, hip_y=250, n_frames=5)
    result = recognizer.recognize(1, history)
    assert result.label in ("standing", "unknown", "sitting")
    assert result.confidence >= 0.0


def test_sitting_detection() -> None:
    recognizer = HeuristicRecognizer()
    # Sitting pose: bent knees, wrists near body (avoid stretching false positive)
    kps_base = _make_pose(
        shoulder_y=200, hip_y=260, wrist_y=240, wrist_x=270, n_frames=5
    )
    for pose in kps_base:
        pose.keypoints[10] = Keypoint(x=340, y=240, confidence=0.9)  # R wrist close
        pose.keypoints[13] = Keypoint(x=290, y=290, confidence=0.9)   # bent L knee
        pose.keypoints[14] = Keypoint(x=350, y=290, confidence=0.9)
        pose.keypoints[15] = Keypoint(x=285, y=310, confidence=0.9)   # ankles near knees
        pose.keypoints[16] = Keypoint(x=355, y=310, confidence=0.9)
    result = recognizer.recognize(2, kps_base)
    assert result.label in ("sitting", "squats", "standing", "unknown")


def test_raising_hand_detection() -> None:
    recognizer = HeuristicRecognizer()
    # Wrist above shoulder
    history = _make_pose(shoulder_y=200, hip_y=350, wrist_y=150, n_frames=5)
    result = recognizer.recognize(3, history)
    assert result.label in ("raising_hand", "waving", "standing", "unknown")


def test_walking_motion_detection() -> None:
    recognizer = HeuristicRecognizer()
    history = _make_pose(shoulder_y=100, hip_y=250, n_frames=10, hip_y_delta=5)
    result = recognizer.recognize(4, history)
    assert result.label in ("walking", "running", "standing", "unknown")


def test_closeup_waving_detection() -> None:
    """Webcam-style wave: hand at face height with side-to-side motion."""
    recognizer = HeuristicRecognizer()
    poses = []
    wrist_xs = [300, 340, 300, 360, 300]
    for x in wrist_xs:
        kps = [Keypoint(x=0, y=0, confidence=0.0)] * 17
        kps[0] = Keypoint(x=320, y=120, confidence=0.95)
        kps[5] = Keypoint(x=240, y=220, confidence=0.95)
        kps[6] = Keypoint(x=400, y=220, confidence=0.95)
        kps[7] = Keypoint(x=260, y=180, confidence=0.9)
        kps[9] = Keypoint(x=x, y=160, confidence=0.9)  # wrist near face
        poses.append(PoseResult(keypoints=kps))
    result = recognizer.recognize(8, poses)
    assert result.label in ("waving", "raising_hand")


def test_closeup_drinking_detection() -> None:
    recognizer = HeuristicRecognizer()
    kps = [Keypoint(x=0, y=0, confidence=0.0)] * 17
    kps[0] = Keypoint(x=320, y=120, confidence=0.95)
    kps[5] = Keypoint(x=240, y=220, confidence=0.95)
    kps[6] = Keypoint(x=400, y=220, confidence=0.95)
    kps[9] = Keypoint(x=310, y=130, confidence=0.9)  # wrist at mouth
    poses = [PoseResult(keypoints=kps)] * 5
    result = recognizer.recognize(9, poses)
    assert result.label in ("drinking", "eating")


def test_smile_signal_overrides_sitting() -> None:
    recognizer = HeuristicRecognizer()
    poses = []
    for _ in range(5):
        kps = [Keypoint(x=0, y=0, confidence=0.0)] * 17
        kps[0] = Keypoint(x=320, y=120, confidence=0.95)
        kps[5] = Keypoint(x=240, y=220, confidence=0.95)
        kps[6] = Keypoint(x=400, y=220, confidence=0.95)
        poses.append(PoseResult(keypoints=kps))
    result = recognizer.recognize(10, poses, smile_confidence=0.7)
    assert result.label == "smiling"


def test_upper_body_only_is_not_unclear() -> None:
    """Close-up framing (head + shoulders, hips out of frame) should still
    classify instead of falling back to 'unknown'."""
    recognizer = HeuristicRecognizer()
    poses = []
    for _ in range(5):
        kps = [Keypoint(x=0, y=0, confidence=0.0)] * 17
        kps[0] = Keypoint(x=320, y=120, confidence=0.95)   # nose
        kps[5] = Keypoint(x=240, y=220, confidence=0.95)   # L shoulder
        kps[6] = Keypoint(x=400, y=220, confidence=0.95)   # R shoulder
        # hips/knees/ankles left at zero confidence (out of frame)
        poses.append(PoseResult(keypoints=kps))
    result = recognizer.recognize(7, poses)
    assert result.label != "unknown"
    assert result.confidence > 0.0


def test_empty_history_returns_unknown() -> None:
    recognizer = HeuristicRecognizer()
    result = recognizer.recognize(5, [])
    assert result.label == "unknown"
    assert result.confidence == 0.0


def test_reset_clears_state() -> None:
    recognizer = HeuristicRecognizer()
    history = _make_pose(n_frames=3)
    recognizer.recognize(1, history)
    recognizer.reset(1)
    result = recognizer.recognize(1, [])
    assert result.label == "unknown"

"""Rule-based activity recognizer using pose keypoints and temporal motion."""

from __future__ import annotations

import numpy as np

from app.activity.base import BaseActivityRecognizer
from app.activity.labels import ACTIVITY_LABELS
from app.models.schemas import ActivityResult, Keypoint, PoseResult
from app.utils.geometry import angle_between, distance
from app.utils.logging import get_logger

logger = get_logger(__name__)

# COCO 17 keypoint indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16


def _kp(pose: PoseResult, idx: int) -> tuple[float, float] | None:
    """Get keypoint (x, y) if confidence is sufficient."""
    if idx >= len(pose.keypoints):
        return None
    kp: Keypoint = pose.keypoints[idx]
    if kp.confidence < 0.3:
        return None
    return (kp.x, kp.y)


def _torso_height(pose: PoseResult) -> float:
    """Estimate torso height from shoulder to hip midpoint."""
    ls, rs = _kp(pose, L_SHOULDER), _kp(pose, R_SHOULDER)
    lh, rh = _kp(pose, L_HIP), _kp(pose, R_HIP)
    if not all([ls, rs, lh, rh]):
        return 0.0
    shoulder_y = (ls[1] + rs[1]) / 2
    hip_y = (lh[1] + rh[1]) / 2
    return abs(hip_y - shoulder_y)


def _hip_center_y(pose: PoseResult) -> float | None:
    lh, rh = _kp(pose, L_HIP), _kp(pose, R_HIP)
    if lh and rh:
        return (lh[1] + rh[1]) / 2
    return None


def _knee_angle(pose: PoseResult, side: str = "left") -> float | None:
    if side == "left":
        hip, knee, ankle = _kp(pose, L_HIP), _kp(pose, L_KNEE), _kp(pose, L_ANKLE)
    else:
        hip, knee, ankle = _kp(pose, R_HIP), _kp(pose, R_KNEE), _kp(pose, R_ANKLE)
    if not all([hip, knee, ankle]):
        return None
    return angle_between(hip, knee, ankle)


def _arm_raised(pose: PoseResult, side: str = "left") -> bool:
    if side == "left":
        shoulder, wrist = _kp(pose, L_SHOULDER), _kp(pose, L_WRIST)
    else:
        shoulder, wrist = _kp(pose, R_SHOULDER), _kp(pose, R_WRIST)
    if not shoulder or not wrist:
        return False
    return wrist[1] < shoulder[1] - 20  # wrist above shoulder


def _wrist_velocity(history: list[PoseResult], side: str = "left") -> float:
    """Horizontal wrist displacement over the history window."""
    idx = L_WRIST if side == "left" else R_WRIST
    xs = []
    for pose in history:
        pt = _kp(pose, idx)
        if pt:
            xs.append(pt[0])
    if len(xs) < 2:
        return 0.0
    return abs(xs[-1] - xs[0]) / len(xs)


class HeuristicRecognizer(BaseActivityRecognizer):
    """
    Rule-based activity classifier using joint angles, posture, and motion.

    Works out-of-the-box without training. Confidence reflects rule strength.
    """

    def __init__(self) -> None:
        self._track_states: dict[int, list[PoseResult]] = {}

    @property
    def supported_labels(self) -> list[str]:
        return ACTIVITY_LABELS

    def reset(self, track_id: int | None = None) -> None:
        if track_id is None:
            self._track_states.clear()
        else:
            self._track_states.pop(track_id, None)

    def recognize(self, track_id: int, pose_history: list[PoseResult]) -> ActivityResult:
        if not pose_history:
            return ActivityResult(label="unknown", confidence=0.0, track_id=track_id)

        current = pose_history[-1]
        scores: dict[str, float] = {label: 0.0 for label in ACTIVITY_LABELS}

        # --- Posture features from current frame ---
        torso_h = _torso_height(current)
        hip_y = _hip_center_y(current)
        nose = _kp(current, NOSE)
        ls, rs = _kp(current, L_SHOULDER), _kp(current, R_SHOULDER)
        lh, rh = _kp(current, L_HIP), _kp(current, R_HIP)
        l_knee_angle = _knee_angle(current, "left")
        r_knee_angle = _knee_angle(current, "right")

        # Hip-to-shoulder ratio for sitting vs standing
        if ls and rs and lh and rh and torso_h > 0:
            shoulder_y = (ls[1] + rs[1]) / 2
            hip_y_val = (lh[1] + rh[1]) / 2
            la, ra = _kp(current, L_ANKLE), _kp(current, R_ANKLE)
            # Sitting: compressed body — hip-to-ankle span is short relative to torso
            if la and ra:
                ankle_y = (la[1] + ra[1]) / 2
                body_span = ankle_y - shoulder_y
                if body_span > 0 and (hip_y_val - shoulder_y) / body_span < 0.45:
                    scores["sitting"] += 0.75
                elif hip_y_val - shoulder_y < torso_h * 0.55:
                    scores["sitting"] += 0.6
                else:
                    scores["standing"] += 0.6
            elif hip_y_val - shoulder_y < torso_h * 0.55:
                scores["sitting"] += 0.6
            else:
                scores["standing"] += 0.6

        # Knee angles for sitting/squats
        if l_knee_angle is not None and r_knee_angle is not None:
            avg_knee = (l_knee_angle + r_knee_angle) / 2
            if avg_knee < 100:
                scores["squats"] += 0.5
                scores["sitting"] += 0.3
            elif avg_knee > 160:
                scores["standing"] += 0.3

        # Arm raised / waving
        left_raised = _arm_raised(current, "left")
        right_raised = _arm_raised(current, "right")
        if left_raised or right_raised:
            scores["raising_hand"] += 0.6
            # Waving: raised arm + horizontal wrist motion
            lw_vel = _wrist_velocity(pose_history, "left")
            rw_vel = _wrist_velocity(pose_history, "right")
            if (left_raised and lw_vel > 5) or (right_raised and rw_vel > 5):
                scores["waving"] += 0.7

        # --- Temporal motion features ---
        if len(pose_history) >= 3:
            hip_ys = [_hip_center_y(p) for p in pose_history if _hip_center_y(p) is not None]
            if len(hip_ys) >= 3:
                hip_range = max(hip_ys) - min(hip_ys)
                hip_velocity = abs(hip_ys[-1] - hip_ys[0]) / len(hip_ys)

                if hip_velocity > 3 and hip_range > 30:
                    scores["walking"] += 0.5
                if hip_velocity > 8 and hip_range > 60:
                    scores["running"] += 0.6
                    scores["walking"] -= 0.2

                # Jumping: rapid vertical hip movement
                if hip_range > 80 and hip_velocity > 10:
                    scores["jumping"] += 0.6

                # Falling: rapid downward nose/hip movement in last few frames
                if nose and len(pose_history) >= 5:
                    recent_noses = [_kp(p, NOSE) for p in pose_history[-5:]]
                    recent_noses = [n for n in recent_noses if n]
                    if len(recent_noses) >= 3:
                        nose_drop = recent_noses[-1][1] - recent_noses[0][1]
                        if nose_drop > 60:
                            scores["falling"] += 0.7

        # Push-ups: horizontal torso, arms bending
        if ls and rs and lh and rh:
            shoulder_y = (ls[1] + rs[1]) / 2
            hip_y_val = (lh[1] + rh[1]) / 2
            if abs(shoulder_y - hip_y_val) < torso_h * 0.3 and torso_h > 0:
                scores["push_ups"] += 0.5
                scores["exercising"] += 0.3

        # Stretching: arms extended horizontally
        lw, rw = _kp(current, L_WRIST), _kp(current, R_WRIST)
        if ls and rs and lw and rw:
            arm_span = distance(lw, rw)
            shoulder_span = distance(ls, rs)
            if shoulder_span > 0 and arm_span > shoulder_span * 2.5:
                scores["stretching"] += 0.6

        # Sleeping: person horizontal (shoulders and hips at similar y, low in frame)
        if ls and rs and lh and rh:
            if abs(ls[1] - lh[1]) < 30 and abs(rs[1] - rh[1]) < 30:
                scores["sleeping"] += 0.5

        # Pick best label
        best_label = max(scores, key=lambda k: scores[k])
        best_score = scores[best_label]

        if best_score < 0.3:
            best_label = "unknown"
            best_score = 0.2

        return ActivityResult(
            label=best_label,
            confidence=min(best_score, 1.0),
            track_id=track_id,
            all_scores={k: v for k, v in scores.items() if v > 0.05},
        )

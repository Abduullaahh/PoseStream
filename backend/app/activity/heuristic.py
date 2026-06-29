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
L_EYE, R_EYE = 1, 2
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

# Labels that should win over generic posture (e.g. sitting) when scored.
_INTERACTION_LABELS = frozenset(
    {
        "waving",
        "raising_hand",
        "drinking",
        "eating",
        "using_phone",
        "typing",
        "using_laptop",
        "reading",
        "writing",
        "smiling",
    }
)


def _kp(pose: PoseResult, idx: int, min_conf: float = 0.25) -> tuple[float, float] | None:
    """Get keypoint (x, y) if confidence is sufficient."""
    if idx >= len(pose.keypoints):
        return None
    kp: Keypoint = pose.keypoints[idx]
    if kp.confidence < min_conf:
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


def _shoulder_width(pose: PoseResult) -> float:
    """Distance between left and right shoulders."""
    ls, rs = _kp(pose, L_SHOULDER), _kp(pose, R_SHOULDER)
    if not ls or not rs:
        return 0.0
    return distance(ls, rs)


def _effective_scale(pose: PoseResult) -> float:
    """
    Body scale reference for normalizing pose features.

    Prefers torso height (shoulder->hip). When hips are not visible (e.g. a
    close-up upper-body webcam view), falls back to shoulder width, which is
    roughly 0.7x torso height for an average adult.
    """
    torso_h = _torso_height(pose)
    if torso_h > 0:
        return torso_h
    sw = _shoulder_width(pose)
    if sw > 0:
        return sw * 1.4
    return 0.0


def _upper_body_only(pose: PoseResult) -> bool:
    """Shoulders visible but no hips — typical close-up framing."""
    ls, rs = _kp(pose, L_SHOULDER), _kp(pose, R_SHOULDER)
    lh, rh = _kp(pose, L_HIP), _kp(pose, R_HIP)
    return bool(ls and rs) and not (lh and rh)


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


def _arm_raised(pose: PoseResult, side: str, scale: float) -> bool:
    if side == "left":
        shoulder, elbow, wrist = (
            _kp(pose, L_SHOULDER),
            _kp(pose, L_ELBOW),
            _kp(pose, L_WRIST),
        )
    else:
        shoulder, elbow, wrist = (
            _kp(pose, R_SHOULDER),
            _kp(pose, R_ELBOW),
            _kp(pose, R_WRIST),
        )
    if not shoulder:
        return False
    margin = max(scale * 0.08, 12.0)
    if wrist and wrist[1] < shoulder[1] + margin:
        return True
    if elbow and elbow[1] < shoulder[1] + margin * 0.5:
        return True
    return False


def _hand_in_wave_zone(pose: PoseResult, side: str, scale: float) -> bool:
    """Hand lifted to chest/face height — typical webcam wave, not necessarily above shoulder."""
    if _arm_raised(pose, side, scale):
        return True
    if side == "left":
        shoulder, wrist = _kp(pose, L_SHOULDER), _kp(pose, L_WRIST)
    else:
        shoulder, wrist = _kp(pose, R_SHOULDER), _kp(pose, R_WRIST)
    nose = _kp(pose, NOSE)
    if not shoulder or not wrist:
        return False
    # Wrist in upper body: above mid-chest / near face level
    chest_line = shoulder[1] + scale * 0.35
    if wrist[1] < chest_line:
        return True
    if nose and distance(nose, wrist) < scale * 0.85:
        return True
    return False


def _wrist_near_face(pose: PoseResult, side: str, scale: float) -> bool:
    """Wrist raised near mouth/nose — drinking or eating."""
    nose = _kp(pose, NOSE)
    wrist = _kp(pose, L_WRIST if side == "left" else R_WRIST)
    if not nose or not wrist or scale <= 0:
        return False
    # Drinking/eating: hand at mouth level, not raised overhead (wave)
    if wrist[1] < nose[1] - scale * 0.12:
        return False
    near = distance(nose, wrist) < scale * 0.65
    at_face_level = abs(wrist[1] - nose[1]) < scale * 0.35
    return near and at_face_level


def _wrist_near_ear(pose: PoseResult, side: str, scale: float) -> bool:
    """Wrist beside head at ear level — phone call pose."""
    nose = _kp(pose, NOSE)
    ear = _kp(pose, 3 if side == "left" else 4, min_conf=0.15)
    shoulder = _kp(pose, L_SHOULDER if side == "left" else R_SHOULDER)
    wrist = _kp(pose, L_WRIST if side == "left" else R_WRIST)
    if not nose or not wrist or scale <= 0:
        return False
    # Phone is to the side of the face, not in front (drink/wave)
    if abs(wrist[0] - nose[0]) < scale * 0.3:
        return False
    ref_y = ear[1] if ear else nose[1]
    at_ear_level = abs(wrist[1] - ref_y) < scale * 0.4
    beside_head = True
    if shoulder:
        offset = scale * 0.08
        beside_head = (
            wrist[0] < shoulder[0] - offset
            if side == "left"
            else wrist[0] > shoulder[0] + offset
        )
    if ear:
        return beside_head and distance(ear, wrist) < scale * 0.55
    return beside_head and at_ear_level and distance(nose, wrist) < scale * 0.95


def _typing_posture(pose: PoseResult, scale: float) -> bool:
    """Seated/standing with both wrists forward at desk height."""
    ls, rs = _kp(pose, L_SHOULDER), _kp(pose, R_SHOULDER)
    lw, rw = _kp(pose, L_WRIST), _kp(pose, R_WRIST)
    le, re = _kp(pose, L_ELBOW), _kp(pose, R_ELBOW)
    if not all([ls, rs]) or scale <= 0:
        return False
    shoulder_y = (ls[1] + rs[1]) / 2
    # Accept wrists or elbows (wrists often below frame when typing)
    left_low = lw or le
    right_low = rw or re
    if not left_low or not right_low:
        return False
    arms_forward = (
        shoulder_y + scale * 0.12 < left_low[1] < shoulder_y + scale * 0.75
        and shoulder_y + scale * 0.12 < right_low[1] < shoulder_y + scale * 0.75
    )
    arms_level = abs(left_low[1] - right_low[1]) < scale * 0.45
    in_front = (
        left_low[1] < shoulder_y + scale * 1.4
        and right_low[1] < shoulder_y + scale * 1.4
    )
    between_shoulders = (
        min(ls[0], rs[0]) - scale * 0.3 <= left_low[0] <= max(ls[0], rs[0]) + scale * 0.3
        and min(ls[0], rs[0]) - scale * 0.3 <= right_low[0] <= max(ls[0], rs[0]) + scale * 0.3
    )
    return arms_forward and arms_level and in_front and between_shoulders


def _head_tilted_down(pose: PoseResult, scale: float) -> bool:
    """Nose noticeably below shoulder line — reading/writing."""
    nose = _kp(pose, NOSE)
    ls, rs = _kp(pose, L_SHOULDER), _kp(pose, R_SHOULDER)
    if not nose or not ls or not rs or scale <= 0:
        return False
    shoulder_y = (ls[1] + rs[1]) / 2
    return nose[1] > shoulder_y + scale * 0.08


def _bending_to_pick_up(pose: PoseResult, history: list[PoseResult], torso_h: float) -> bool:
    """Deep bend with arm reaching low — picking something up."""
    ls, rs = _kp(pose, L_SHOULDER), _kp(pose, R_SHOULDER)
    lh, rh = _kp(pose, L_HIP), _kp(pose, R_HIP)
    lw, rw = _kp(pose, L_WRIST), _kp(pose, R_WRIST)
    if not all([ls, rs, lh, rh]) or torso_h <= 0:
        return False
    shoulder_y = (ls[1] + rs[1]) / 2
    hip_y = (lh[1] + rh[1]) / 2
    compressed_torso = hip_y - shoulder_y < torso_h * 0.45
    arm_low = False
    if lw and lw[1] > hip_y:
        arm_low = True
    if rw and rw[1] > hip_y:
        arm_low = True
    if not (compressed_torso and arm_low):
        return False
    if len(history) >= 4:
        hip_ys = [_hip_center_y(p) for p in history[-4:] if _hip_center_y(p) is not None]
        if len(hip_ys) >= 3 and max(hip_ys) - min(hip_ys) > torso_h * 0.2:
            return True
    return compressed_torso and arm_low


def _wrist_swing(history: list[PoseResult], side: str, scale: float) -> float:
    """Horizontal wrist travel normalized by body scale — used for waving."""
    idx = L_WRIST if side == "left" else R_WRIST
    xs: list[float] = []
    for pose in history:
        pt = _kp(pose, idx, min_conf=0.2)
        if pt:
            xs.append(pt[0])
    if len(xs) < 3 or scale <= 0:
        return 0.0
    return (max(xs) - min(xs)) / scale


def _wrist_velocity(history: list[PoseResult], side: str = "left", scale: float = 1.0) -> float:
    """Horizontal wrist displacement over the history window."""
    idx = L_WRIST if side == "left" else R_WRIST
    xs = []
    for pose in history:
        pt = _kp(pose, idx)
        if pt:
            xs.append(pt[0])
    if len(xs) < 2:
        return 0.0
    vel = abs(xs[-1] - xs[0]) / len(xs)
    return vel / max(scale, 1.0)


def _pick_best_label(scores: dict[str, float]) -> tuple[str, float]:
    """Prefer specific interaction labels over generic posture when scored strongly."""
    best_label = max(scores, key=lambda k: scores[k])
    best_score = scores[best_label]

    interaction_best = max(
        ((label, scores[label]) for label in _INTERACTION_LABELS if scores[label] > 0),
        key=lambda item: item[1],
        default=(None, 0.0),
    )
    inter_label, inter_score = interaction_best

    if inter_label and inter_score >= 0.5:
        posture_labels = {"sitting", "standing", "unknown"}
        if inter_score > best_score:
            return inter_label, inter_score
        if best_label in posture_labels and inter_score >= best_score * 0.92:
            return inter_label, inter_score

    return best_label, best_score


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

    def recognize(
        self,
        track_id: int,
        pose_history: list[PoseResult],
        *,
        smile_confidence: float = 0.0,
    ) -> ActivityResult:
        if not pose_history:
            return ActivityResult(label="unknown", confidence=0.0, track_id=track_id)

        current = pose_history[-1]
        scores: dict[str, float] = {label: 0.0 for label in ACTIVITY_LABELS}
        scale = _effective_scale(current)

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

        # Arm raised / waving (scale-aware for close-up webcam)
        left_raised = _arm_raised(current, "left", scale) if scale > 0 else False
        right_raised = _arm_raised(current, "right", scale) if scale > 0 else False
        left_wave_zone = _hand_in_wave_zone(current, "left", scale) if scale > 0 else False
        right_wave_zone = _hand_in_wave_zone(current, "right", scale) if scale > 0 else False

        if left_raised or right_raised:
            scores["raising_hand"] += 0.65

        if scale > 0 and len(pose_history) >= 3:
            for side, in_zone in (("left", left_wave_zone), ("right", right_wave_zone)):
                swing = _wrist_swing(pose_history, side, scale)
                vel = _wrist_velocity(pose_history, side, scale)
                if in_zone and (swing > 0.12 or vel > 0.04):
                    scores["waving"] += 0.8
                    scores["drinking"] = max(0.0, scores["drinking"] - 0.5)
                    scores["using_phone"] = max(0.0, scores["using_phone"] - 0.5)
                elif in_zone and swing > 0.06:
                    scores["waving"] += 0.55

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

        # Object / interaction poses (higher specificity).
        if scale > 0:
            if _wrist_near_face(current, "left", scale) or _wrist_near_face(
                current, "right", scale
            ):
                scores["drinking"] += 0.75
                lw_face = _wrist_near_face(current, "left", scale)
                rw_face = _wrist_near_face(current, "right", scale)
                if lw_face and rw_face:
                    scores["eating"] += 0.7
                    scores["drinking"] -= 0.2

            if _wrist_near_ear(current, "left", scale) or _wrist_near_ear(
                current, "right", scale
            ):
                scores["using_phone"] += 0.8

            if _typing_posture(current, scale):
                scores["typing"] += 0.7
                scores["using_laptop"] += 0.65

            if _head_tilted_down(current, scale) and _typing_posture(current, scale):
                scores["reading"] += 0.55
                scores["writing"] += 0.5

            if torso_h > 0 and _bending_to_pick_up(current, pose_history, torso_h):
                scores["picking_up_backpack"] += 0.65

        # Upper-body-only fallback: seated at desk when hips are out of frame.
        # Keep score low so gestures can override it.
        if _upper_body_only(current):
            scores["sitting"] += 0.32
            if left_raised or right_raised:
                scores["raising_hand"] += 0.05

        if smile_confidence >= 0.45:
            scores["smiling"] += smile_confidence

        # Pick best label (interaction beats generic sitting/standing)
        best_label, best_score = _pick_best_label(scores)

        if best_score < 0.3:
            best_label = "unknown"
            best_score = 0.2

        return ActivityResult(
            label=best_label,
            confidence=min(best_score, 1.0),
            track_id=track_id,
            all_scores={k: v for k, v in scores.items() if v > 0.05},
        )

"""Test configuration and settings loading."""

from app.config import get_settings


def test_settings_loads_with_defaults() -> None:
    settings = get_settings()
    assert settings.app_host == "0.0.0.0"
    assert settings.app_port == 8000
    assert settings.resolved_device in ("cpu", "cuda")
    assert settings.detection_model == "yolo11n.pt"
    assert settings.pose_backend in ("mediapipe", "yolo_pose")
    assert settings.activity_backend in ("heuristic", "temporal_nn")


def test_settings_detection_thresholds_in_range() -> None:
    settings = get_settings()
    assert 0.0 <= settings.detection_confidence <= 1.0
    assert 0.0 <= settings.pose_confidence <= 1.0
    assert settings.activity_history_frames >= 5

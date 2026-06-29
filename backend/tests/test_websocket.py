"""Tests for WebSocket protocol helpers."""

import base64
import json

import cv2
import numpy as np
import pytest

from app.websocket.protocol import decode_frame, encode_frame_for_test, encode_result


def test_encode_decode_roundtrip() -> None:
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    payload = encode_frame_for_test(frame, frame_id=42)
    decoded = decode_frame(payload)
    assert decoded.shape[0] > 0
    assert decoded.shape[1] > 0


def test_decode_raw_base64() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", frame)
    b64 = base64.b64encode(buf).decode("utf-8")
    decoded = decode_frame(b64)
    assert decoded is not None


def test_encode_result_json() -> None:
    result = {"frame_id": 1, "persons": [], "fps": 25.0}
    encoded = encode_result(result)
    parsed = json.loads(encoded)
    assert parsed["fps"] == 25.0


def test_decode_invalid_raises() -> None:
    with pytest.raises((ValueError, Exception)):
        decode_frame("not-valid-base64!!!")

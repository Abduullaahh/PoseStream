"""WebSocket protocol helpers for frame streaming."""

from __future__ import annotations

import base64
import json
from typing import Any

import cv2
import numpy as np


def decode_frame(payload: str | bytes) -> np.ndarray:
    """
    Decode a base64-encoded JPEG frame from the client into a BGR numpy array.

    Accepts raw base64 string or JSON {"frame": "<base64>", "frame_id": N}.
    """
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")

    try:
        data = json.loads(payload)
        b64 = data.get("frame", data.get("data", ""))
        frame_id = data.get("frame_id")
    except (json.JSONDecodeError, AttributeError):
        b64 = payload
        frame_id = None

    img_bytes = base64.b64decode(b64)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Failed to decode frame image")
    return frame


def encode_result(result: dict[str, Any]) -> str:
    """Serialize an inference result dict to JSON string."""
    return json.dumps(result)


def encode_frame_for_test(frame: np.ndarray, frame_id: int = 0) -> str:
    """Encode a BGR frame to base64 JPEG for testing."""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    b64 = base64.b64encode(buf).decode("utf-8")
    return json.dumps({"frame": b64, "frame_id": frame_id})

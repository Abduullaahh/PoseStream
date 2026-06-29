"""Tests for FastAPI HTTP and WebSocket endpoints."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.websocket.protocol import encode_frame_for_test


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app()
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["name"] == "PoseStream"
    assert "device" in data
    assert "pose_backend" in data


def test_websocket_inference_roundtrip(client: TestClient) -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    payload = encode_frame_for_test(frame, frame_id=1)

    with client.websocket_connect("/ws/inference") as ws:
        ws.send_text(payload)
        result = ws.receive_json()
        assert result["frame_id"] == 1
        assert "persons" in result
        assert isinstance(result["persons"], list)

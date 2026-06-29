"""WebSocket connection handler for real-time PoseStream inference."""

from __future__ import annotations

import json

from fastapi import WebSocket, WebSocketDisconnect

from app.pipeline.inference import InferencePipeline
from app.utils.logging import get_logger
from app.websocket.protocol import decode_frame

logger = get_logger(__name__)


class ConnectionManager:
    """Manages active WebSocket connections."""

    def __init__(self) -> None:
        self.active: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active.append(websocket)
        logger.info("WebSocket client connected (%d active)", len(self.active))

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active:
            self.active.remove(websocket)
        logger.info("WebSocket client disconnected (%d active)", len(self.active))


manager = ConnectionManager()


async def handle_inference_stream(
    websocket: WebSocket,
    pipeline: InferencePipeline,
) -> None:
    """
    Main WebSocket loop: receive frames, run inference, send results.

    Protocol:
      Client -> Server: {"frame": "<base64 JPEG>", "frame_id": N}
      Server -> Client: {"frame_id": N, "persons": [...], "fps": F, "processing_ms": M}
    """
    await manager.connect(websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
                frame_id = data.get("frame_id", 0)
                frame = decode_frame(raw)
            except (json.JSONDecodeError, ValueError) as exc:
                await websocket.send_json({"error": str(exc), "frame_id": 0})
                continue

            result = pipeline.process(frame, frame_id=frame_id)
            await websocket.send_json(result.to_dict())

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        pipeline.reset()
    except Exception as exc:
        logger.exception("WebSocket error: %s", exc)
        manager.disconnect(websocket)
        pipeline.reset()

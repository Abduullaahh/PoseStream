"""FastAPI application factory and HTTP routes."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.pipeline.inference import InferencePipeline
from app.utils.logging import get_logger, setup_logging
from app.websocket.handler import handle_inference_stream

logger = get_logger(__name__)

_pipeline: InferencePipeline | None = None


def get_pipeline() -> InferencePipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = InferencePipeline()
    return _pipeline


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    logger.info("Starting PoseStream backend on %s:%d", settings.app_host, settings.app_port)
    pipeline = get_pipeline()
    pipeline.warmup()
    yield
    logger.info("Shutting down PoseStream backend")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="PoseStream API",
        description="Real-time human activity recognition via WebSocket",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict:
        pipeline = get_pipeline()
        return {
            "status": "ok",
            "name": "PoseStream",
            "device": settings.resolved_device,
            "fps": pipeline.last_fps,
            "pose_backend": settings.pose_backend,
            "activity_backend": settings.activity_backend,
        }

    @app.websocket("/ws/inference")
    async def ws_inference(websocket: WebSocket) -> None:
        await handle_inference_stream(websocket, get_pipeline())

    return app


app = create_app()

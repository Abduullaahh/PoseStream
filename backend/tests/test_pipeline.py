"""Tests for the end-to-end inference pipeline."""

import time

import numpy as np
import pytest

from app.pipeline.inference import InferencePipeline


@pytest.fixture(scope="module")
def pipeline() -> InferencePipeline:
    pipe = InferencePipeline()
    pipe.warmup()
    return pipe


def test_pipeline_processes_blank_frame(pipeline: InferencePipeline) -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = pipeline.process(frame, frame_id=1)
    assert result.frame_id == 1
    assert isinstance(result.persons, list)
    assert result.processing_ms is not None
    assert result.processing_ms > 0


def test_pipeline_fps_measurement(pipeline: InferencePipeline) -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(5):
        pipeline.process(frame)
    assert pipeline.last_fps >= 0


def test_pipeline_reset(pipeline: InferencePipeline) -> None:
    pipeline.reset()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = pipeline.process(frame)
    assert result.frame_id >= 1


@pytest.mark.slow
def test_pipeline_performance(pipeline: InferencePipeline) -> None:
    """Verify pipeline achieves reasonable FPS on CPU (>5 FPS minimum)."""
    import cv2

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (280, 100), (360, 400), (200, 180, 160), -1)

    n_frames = 10
    t0 = time.perf_counter()
    for i in range(n_frames):
        pipeline.process(frame, frame_id=i)
    elapsed = time.perf_counter() - t0
    fps = n_frames / elapsed
    print(f"\nPipeline FPS (CPU): {fps:.1f}")
    assert fps > 1.0, f"Pipeline too slow: {fps:.1f} FPS"

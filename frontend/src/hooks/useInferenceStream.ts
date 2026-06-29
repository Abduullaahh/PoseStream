import { useCallback, useRef, useState } from "react";
import type { FrameResult } from "../types";
import { useWebcam } from "./useWebcam";
import { useWebSocket } from "./useWebSocket";

const CAPTURE_WIDTH = 640;
const JPEG_QUALITY = 0.75;
const TARGET_FPS = 15;

export function useInferenceStream() {
  const { videoRef, error: camError, active, start, stop } = useWebcam({
    width: CAPTURE_WIDTH,
    height: 480,
  });

  const [latestResult, setLatestResult] = useState<FrameResult | null>(null);
  const [streaming, setStreaming] = useState(false);
  const frameIdRef = useRef(0);
  const intervalRef = useRef<number | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const handleMessage = useCallback((raw: string) => {
    try {
      const result = JSON.parse(raw) as FrameResult;
      setLatestResult(result);
    } catch {
      /* ignore malformed messages */
    }
  }, []);

  const { status: wsStatus, connect, disconnect, send } = useWebSocket(handleMessage);

  const captureAndSend = useCallback(() => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) return;

    if (!canvasRef.current) {
      canvasRef.current = document.createElement("canvas");
    }
    const canvas = canvasRef.current;
    canvas.width = video.videoWidth || CAPTURE_WIDTH;
    canvas.height = video.videoHeight || 480;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL("image/jpeg", JPEG_QUALITY);
    const b64 = dataUrl.split(",")[1];

    frameIdRef.current += 1;
    send(JSON.stringify({ frame: b64, frame_id: frameIdRef.current }));
  }, [videoRef, send]);

  const startStreaming = useCallback(async () => {
    if (!active) await start();
    connect();
    setStreaming(true);
    const intervalMs = 1000 / TARGET_FPS;
    intervalRef.current = window.setInterval(captureAndSend, intervalMs);
  }, [active, start, connect, captureAndSend]);

  const stopStreaming = useCallback(() => {
    if (intervalRef.current !== null) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    setStreaming(false);
    disconnect();
    stop();
    setLatestResult(null);
  }, [disconnect, stop]);

  return {
    videoRef,
    latestResult,
    streaming,
    wsStatus,
    camError,
    startStreaming,
    stopStreaming,
  };
}

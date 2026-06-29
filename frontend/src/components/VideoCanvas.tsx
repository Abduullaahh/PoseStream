import { useEffect, useRef } from "react";
import type { FrameResult } from "../types";

interface VideoCanvasProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  result: FrameResult | null;
}

const ACTIVITY_COLORS: Record<string, string> = {
  standing: "#22c55e",
  sitting: "#3b82f6",
  walking: "#f59e0b",
  running: "#ef4444",
  jumping: "#a855f7",
  waving: "#06b6d4",
  raising_hand: "#14b8a6",
  falling: "#dc2626",
  unknown: "#6b7280",
};

function formatActivity(label: string): string {
  return label.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function VideoCanvas({ videoRef, result }: VideoCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const draw = () => {
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      if (result?.persons) {
        for (const person of result.persons) {
          const { bbox, track_id, activity, activity_confidence } = person;
          const color = ACTIVITY_COLORS[activity] ?? "#6b7280";

          // Bounding box
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          ctx.strokeRect(
            bbox.x1,
            bbox.y1,
            bbox.x2 - bbox.x1,
            bbox.y2 - bbox.y1
          );

          // Label background
          const label = `#${track_id} ${formatActivity(activity)} (${(activity_confidence * 100).toFixed(0)}%)`;
          ctx.font = "bold 14px system-ui, sans-serif";
          const textW = ctx.measureText(label).width;
          const labelY = Math.max(bbox.y1 - 8, 16);
          ctx.fillStyle = color;
          ctx.fillRect(bbox.x1, labelY - 16, textW + 8, 20);
          ctx.fillStyle = "#fff";
          ctx.fillText(label, bbox.x1 + 4, labelY);

          // Keypoints
          if (person.keypoints) {
            ctx.fillStyle = color;
            for (const kp of person.keypoints) {
              if (kp.confidence > 0.3) {
                ctx.beginPath();
                ctx.arc(kp.x, kp.y, 3, 0, Math.PI * 2);
                ctx.fill();
              }
            }
          }
        }
      }

      requestAnimationFrame(draw);
    };

    const id = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(id);
  }, [videoRef, result]);

  return (
    <div className="video-container">
      <video ref={videoRef} className="video-source" playsInline muted />
      <canvas ref={canvasRef} className="video-overlay" />
    </div>
  );
}

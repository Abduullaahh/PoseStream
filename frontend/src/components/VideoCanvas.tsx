import { useEffect, useRef } from "react";
import type { FrameResult } from "../types";
import { describeActivity } from "../utils/descriptions";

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
  drinking: "#f97316",
  using_phone: "#6366f1",
  typing: "#0ea5e9",
  using_laptop: "#0284c7",
  smiling: "#ec4899",
  picking_up_backpack: "#8b5cf6",
  unknown: "#6b7280",
};

function truncateLabel(text: string, maxLen = 42): string {
  return text.length <= maxLen ? text : `${text.slice(0, maxLen - 1)}…`;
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
          const { bbox, track_id, activity, activity_confidence, activity_description } =
            person;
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
          const description = describeActivity(activity, activity_description);
          const label = truncateLabel(
            `#${track_id} ${description} (${(activity_confidence * 100).toFixed(0)}%)`
          );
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

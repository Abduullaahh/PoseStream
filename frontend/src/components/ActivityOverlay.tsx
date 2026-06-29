import type { FrameResult } from "../types";

interface ActivityOverlayProps {
  result: FrameResult | null;
}

function formatActivity(label: string): string {
  return label.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function ActivityOverlay({ result }: ActivityOverlayProps) {
  if (!result?.persons?.length) {
    return (
      <div className="activity-panel empty">
        <p>No persons detected</p>
      </div>
    );
  }

  return (
    <div className="activity-panel">
      <h3>Detected Activities</h3>
      <ul>
        {result.persons.map((p) => (
          <li key={p.track_id} className="activity-item">
            <span className="track-id">Person #{p.track_id}</span>
            <span className="activity-label">{formatActivity(p.activity)}</span>
            <span className="confidence">
              {(p.activity_confidence * 100).toFixed(0)}%
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

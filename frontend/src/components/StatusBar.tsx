interface StatusBarProps {
  connected: boolean;
  streaming: boolean;
  fps?: number;
  processingMs?: number;
  error?: string | null;
}

export function StatusBar({
  connected,
  streaming,
  fps,
  processingMs,
  error,
}: StatusBarProps) {
  return (
    <div className="status-bar">
      <span className={`status-dot ${connected ? "connected" : "disconnected"}`} />
      <span>{connected ? "Connected" : "Disconnected"}</span>
      {streaming && <span className="badge live">LIVE</span>}
      {fps !== undefined && <span className="metric">FPS: {fps.toFixed(1)}</span>}
      {processingMs !== undefined && (
        <span className="metric">{processingMs.toFixed(0)} ms/frame</span>
      )}
      {error && <span className="error-msg">{error}</span>}
    </div>
  );
}

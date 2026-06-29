import { ActivityOverlay } from "../components/ActivityOverlay";
import { StatusBar } from "../components/StatusBar";
import { VideoCanvas } from "../components/VideoCanvas";
import { useInferenceStream } from "../hooks/useInferenceStream";

export function AppPage() {
  const {
    videoRef,
    latestResult,
    streaming,
    wsStatus,
    camError,
    startStreaming,
    stopStreaming,
  } = useInferenceStream();

  return (
    <div className="app">
      <header className="header">
        <h1>PoseStream</h1>
        <p className="subtitle">Real-time human activity recognition from live video</p>
      </header>

      <StatusBar
        connected={wsStatus.connected}
        streaming={streaming}
        fps={latestResult?.fps}
        processingMs={latestResult?.processing_ms}
        error={camError ?? wsStatus.error}
      />

      <main className="main">
        <VideoCanvas videoRef={videoRef} result={latestResult} />
        <ActivityOverlay result={latestResult} />
      </main>

      <footer className="controls">
        {!streaming ? (
          <button className="btn primary" onClick={startStreaming}>
            Start Camera
          </button>
        ) : (
          <button className="btn danger" onClick={stopStreaming}>
            Stop
          </button>
        )}
      </footer>
    </div>
  );
}

import { useCallback, useEffect, useRef, useState } from "react";
import type { ConnectionStatus } from "../types";

const WS_URL =
  import.meta.env.VITE_WS_URL ??
  `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.hostname}:8000/ws/inference`;

export function useWebSocket(onMessage: (data: string) => void) {
  const [status, setStatus] = useState<ConnectionStatus>({ connected: false });
  const wsRef = useRef<WebSocket | null>(null);
  const onMessageRef = useRef(onMessage);
  onMessageRef.current = onMessage;

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => setStatus({ connected: true });
    ws.onclose = () => setStatus({ connected: false });
    ws.onerror = () =>
      setStatus({ connected: false, error: "WebSocket connection failed" });
    ws.onmessage = (event) => onMessageRef.current(event.data as string);
  }, []);

  const disconnect = useCallback(() => {
    wsRef.current?.close();
    wsRef.current = null;
    setStatus({ connected: false });
  }, []);

  const send = useCallback((payload: string) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(payload);
    }
  }, []);

  useEffect(() => () => wsRef.current?.close(), []);

  return { status, connect, disconnect, send };
}

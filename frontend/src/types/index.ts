export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Keypoint {
  x: number;
  y: number;
  confidence: number;
  name?: string;
}

export interface PersonResult {
  track_id: number;
  bbox: BoundingBox;
  detection_confidence: number;
  activity: string;
  activity_confidence: number;
  activity_description?: string;
  keypoints?: Keypoint[];
}

export interface FrameResult {
  frame_id: number;
  persons: PersonResult[];
  fps?: number;
  processing_ms?: number;
  error?: string;
}

export interface ConnectionStatus {
  connected: boolean;
  error?: string;
}

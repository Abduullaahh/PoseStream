# PoseStream

Real-time Human Activity Recognition from live video. PoseStream detects people, tracks them, estimates body pose, and classifies activities — all streamed over WebSocket to a React frontend.

Built with open-source models only: YOLO11, ByteTrack, YOLO11-pose / MediaPipe, and a pose-based heuristic activity classifier.

## Architecture

```mermaid
flowchart LR
    Webcam["Webcam (React)"]
    WS["FastAPI WebSocket"]
    Pipeline["InferencePipeline"]
    Detect["YOLO11 + ByteTrack"]
    Pose["YOLO11-pose / MediaPipe"]
    Activity["HeuristicRecognizer"]

    Webcam -->|"frames"| WS
    WS --> Pipeline
    Pipeline --> Detect
    Pipeline --> Pose
    Pipeline --> Activity
    Detect -->|"bbox, track_id"| Pipeline
    Pose -->|"keypoints"| Pipeline
    Activity -->|"label, confidence"| Pipeline
    Pipeline -->|"results JSON"| WS
    WS -->|"overlay data"| Webcam
```

## Quick Start

### Backend

```bash
cd backend
pip install -r requirements.txt
python run.py
```

Server runs at `http://localhost:8000`. Health check: `GET /health`. WebSocket: `ws://localhost:8000/ws/inference`.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`, click **Start Camera**.

### Run Tests

```bash
cd backend
python -m pytest tests/ -v
```

## Configuration

Copy `backend/.env.example` to `backend/.env`:

| Variable | Default | Description |
|---|---|---|
| `DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `DETECTION_MODEL` | `yolo11n.pt` | YOLO11 weights |
| `POSE_BACKEND` | `yolo_pose` | `yolo_pose` or `mediapipe` |
| `ACTIVITY_BACKEND` | `heuristic` | `heuristic` or `temporal_nn` |
| `FRAME_DOWNSCALE_WIDTH` | `640` | Resize frames before inference |

## Supported Activities

standing, sitting, walking, running, jumping, waving, raising_hand, falling, typing, using_laptop, using_phone, drinking, eating, reading, writing, sleeping, exercising, push_ups, squats, stretching, smiling, picking_up_backpack

## Tech Stack

- **Backend:** Python, FastAPI, OpenCV, PyTorch, Ultralytics
- **Models:** YOLO11n (detection), ByteTrack (tracking), YOLO11n-pose (pose), heuristic classifier
- **Frontend:** React, TypeScript, Vite
- **Communication:** WebSocket

## Project Structure

```
backend/app/
  api/          FastAPI app
  websocket/    WS protocol + handler
  detection/    YOLO11 detector
  tracking/     ByteTrack tracker
  pose/         Pose estimation (swappable)
  activity/     Activity recognition (swappable)
  pipeline/     End-to-end orchestrator
  models/       Shared schemas
  utils/        Logging, geometry
frontend/src/
  components/   VideoCanvas, ActivityOverlay, StatusBar
  hooks/        useWebcam, useWebSocket, useInferenceStream
  pages/        AppPage
```

## Future Expansion

Interfaces are designed for easy addition of: face recognition, emotion detection, gesture recognition, object detection, person re-ID, event logging, activity timeline, and VideoMAE/MoViNet on GPU.

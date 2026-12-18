We're going to build this as an actual computer-vision system, not just a model that classifies football clips.
The system will have two camera pipelines:
All-22 / coaches film: wide-field player detection, tracking, spatial positioning, and movement reconstruction.
Broadcast film: player detection and tracking under camera movement, zoom, cuts, replays, and occlusion.
Both pipelines will feed the same perception engine and produce the same structured football data. That gives us one system that can eventually understand what is happening on the field regardless of the camera source.
Your RTX 5070 with 12.79 GB VRAM is enough to start building and benchmarking this locally.
1. Project architecture
I suggest Python, PyTorch, OpenCV, and a modular architecture. We'll avoid building a giant monolithic script.
NFL Vision
PROPOSED SYSTEM ARCHITECTURE
VIDEO INPUT LAYER
NFL+ browser playback · All-22 · Broadcast
All-22 adapter
Wide field
Broadcast adapter
Camera cuts / zoom
FRAME ACQUISITION + NORMALIZATION
Capture · Resize · Timestamp · Frame queue
VISUAL PERCEPTION ENGINE
Player detection · Ball detection · Classification
MULTI-OBJECT TRACKING
Persistent IDs · Motion vectors · Re-identification
SPATIOTEMPORAL ENGINE
Trajectories · Interactions · Formation · Actions
FOOTBALL UNDERSTANDING MODEL
Temporal transformer · Play recognition · Predictions
LIVE VISUALIZATION + DATA OUTPUT
Annotated video · Player coordinates · Metrics · Events
One important distinction: the transformer comes later. First, we need to produce reliable visual observations. A transformer trained on bad player tracks will learn bad representations.
2. Python project structure
We'll create this on your F: drive.

text
F:\
└── nfl-vision\
    ├── main.py
    ├── config.py
    ├── requirements.txt
    │
    ├── capture\
    │   ├── __init__.py
    │   ├── base.py
    │   ├── screen_capture.py
    │   └── video_file.py
    │
    ├── perception\
    │   ├── __init__.py
    │   ├── detector.py
    │   ├── player_classifier.py
    │   └── ball_detector.py
    │
    ├── tracking\
    │   ├── __init__.py
    │   ├── tracker.py
    │   └── trajectories.py
    │
    ├── spatial\
    │   ├── field_mapper.py
    │   └── coordinates.py
    │
    ├── temporal\
    │   ├── sequence_builder.py
    │   └── transformer.py
    │
    ├── visualization\
    │   └── overlay.py
    │
    ├── data\
    │   ├── raw\
    │   └── processed\
    │
    └── experiments\
Each component has one responsibility. This will let us replace the detector, tracker, or temporal model without rewriting the rest of the application.
A note on video capture: we'll capture frames from an authorized, visible playback source. Playwright can help launch and control the browser, but it isn't guaranteed to expose protected video pixels. We won't bypass DRM or intercept protected streams. We'll first test permitted desktop capture and verify that the video actually appears in the captured frames.
3. First milestone: live visual perception
Before we attempt football intelligence, our first application should:
Display the original video.
Detect players.
Draw bounding boxes around players.
Assign tracking IDs.
Draw movement vectors.
Display detection confidence.
Display FPS and processing latency.
Work with both camera types.
Broadcast camera cuts will initially reset or complicate tracking; persistent identity across cuts will be a later capability.
For the first detector, we'll use a pretrained YOLO model. It can recognize people immediately, which gives us a baseline before we train a football-specific detector. We'll then improve player detection, add ball detection, and train our own models.
4. Let's implement version 0.1
We'll start with the smallest working system: screen/video input → YOLO player detection → ByteTrack tracking → live overlay.
I'm deliberately not adding a transformer yet. We need to measure what the perception system can actually see first.
Step 1 — Create the project
Open PowerShell and run:

powershell
F:
mkdir nfl-vision
cd nfl-vision

mkdir capture, perception, tracking, spatial, temporal, visualization, data, experiments
mkdir data\raw, data\processed

New-Item main.py
New-Item config.py
New-Item requirements.txt

New-Item capture\__init__.py
New-Item capture\screen_capture.py
New-Item capture\video_file.py

New-Item perception\__init__.py
New-Item perception\detector.py

New-Item visualization\__init__.py
Step 2 — Install dependencies
We'll use your existing PyTorch installation rather than reinstalling it.
Put this in requirements.txt:

text

ultralytics
opencv-python
mss
numpy
Then run:

powershell
python -m pip install -r requirements.txt
Step 3 — Build the capture layer
We need two interchangeable input sources.
capture/screen_capture.py
This captures the visible desktop, including your NFL+ browser playback when it is visible and capturable.

python

import cv2
import mss
import numpy as np


class ScreenCapture:
    def __init__(self, monitor_number=1):
        self.sct = mss.mss()
        self.monitor = self.sct.monitors[monitor_number]

    def read(self):
        screenshot = self.sct.grab(self.monitor)

        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        return True, frame

    def release(self):
        self.sct.close()
capture/video_file.py
This lets us test the exact same vision pipeline against a video input.

python

import cv2


class VideoFile:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)

        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {path}")

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()
Step 4 — Build the detection and tracking engine
This is where computer vision begins.
perception/detector.py

python

from ultralytics import YOLO


class PlayerDetector:
    def __init__(self, model_path="yolo11n.pt"):
        self.model = YOLO(model_path)

    def process(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            classes=[0],          # COCO class 0 = person
            tracker="bytetrack.yaml",
            conf=0.25,
            imgsz=960,
            device=0,
            half=True,
            verbose=False
        )

        return results[0]
A few concepts worth understanding:
YOLO: a neural network that predicts bounding boxes and class probabilities.
Class 0: the pretrained COCO category for people. It doesn't yet know what a football player is.
ByteTrack: associates detections across frames to maintain track IDs.
persist=True: tells the tracker to retain tracking state between successive frames.
imgsz=960: gives the detector more image detail than a smaller 640-pixel input, at a higher computational cost.
half=True: uses half precision on your NVIDIA GPU to improve inference efficiency.
One limitation: ByteTrack IDs are temporary tracking identities, not actual NFL player identities. We'll eventually need jersey recognition and re-identification.
Step 5 — Build the live application
main.py

python

import argparse
import time
import cv2
import torch

from capture.screen_capture import ScreenCapture
from capture.video_file import VideoFile
from perception.detector import PlayerDetector


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        choices=["screen", "video"],
        default="screen"
    )

    parser.add_argument("--path", type=str, default=None)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected.")

    print("GPU:", torch.cuda.get_device_name(0))

    if args.source == "screen":
        source = ScreenCapture()
    else:
        if not args.path:
            raise ValueError("Provide --path for video input.")

        source = VideoFile(args.path)

    print("Loading YOLO model...")
    detector = PlayerDetector()

    print("Starting NFL Vision...")

    previous_time = time.perf_counter()

    try:
        while True:
            success, frame = source.read()

            if not success:
                break

            results = detector.process(frame)

            # Draw detections and tracking IDs
            annotated = results.plot()

            # Performance metrics
            current_time = time.perf_counter()
            elapsed = current_time - previous_time

            fps = 1 / elapsed if elapsed > 0 else 0
            previous_time = current_time

            player_count = len(results.boxes)

            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"Detections: {player_count}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("NFL VISION - Real Time CV", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
Step 6 — Run it
First, test the screen capture:

powershell
python main.py --source screen
Open NFL+ in your browser and display a game. The application should open a second window with detection boxes and tracking IDs.
To test a video file:

powershell
python main.py --source video --path "F:\nfl-vision\data\raw\test.mp4"
If the NFL+ playback area appears black in the captured image, we'll investigate supported capture methods rather than attempting to circumvent its content protection.
5. What we're actually measuring
Our first benchmark should establish these metrics:
Metric
What it tells us
FPS
Processing throughput
Detection count
Number of people detected
Confidence
How certain the detector is
Track IDs
Whether identities persist between frames
Latency
Time required to process each frame
One important thing: a detector finding 22 people doesn't mean it has found all 22 players. It could detect spectators, officials, coaches, or miss players entirely. We'll build proper evaluation around that distinction.
6. Where we're going after this
V0.1 — Live detection and tracking
Get the system running on both input sources.
V0.2 — Football-specific perception
Distinguish players, officials, coaches, and the football. Improve detection on distant All-22 players.
V0.3 — Spatial reconstruction
Map players to field coordinates, estimate movement vectors, and account for camera movement.
V0.4 — Player identity
Jersey numbers, team classification, and re-identification across frames and camera cuts.
V0.5 — Football intelligence
Build temporal sequences of player positions and interactions, then train our own spatiotemporal transformer.
Your first task: complete Steps 1–6 and run the application. Send me the terminal output and a screenshot of the detection window.
We'll use the actual FPS, GPU utilization, and detection quality to decide what to optimize next—not guess.
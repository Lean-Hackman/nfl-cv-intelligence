"""Independent bounded workers; a single coordinator owns state and the journal."""

from collections import deque
from contextlib import closing
from dataclasses import dataclass
import queue
import threading
import time

import cv2
import numpy as np

from nflcv.live.health import FrameHealth
from nflcv.live.session import Journal
from nflcv.live.sync import GameState
from nflcv.vision.overlay import draw
from nflcv.vision.tracking import CutDetector, Trajectories


@dataclass
class CapturedFrame:
    index: int
    captured_at: float
    source_seconds: float
    image: object
    health: str


def put_latest(channel, item):
    """Return the number dropped; never let old video build an unbounded backlog."""
    dropped = 0
    while True:
        try:
            channel.put_nowait(item)
            return dropped
        except queue.Full:
            try:
                channel.get_nowait()
                dropped += 1
            except queue.Empty:
                pass


class DemoCapture:
    fps = 20.0

    def __init__(self):
        self.index = 0

    def read(self):
        frame = np.full((540, 960, 3), (50, 100, 35), dtype=np.uint8)
        for x in range(60, 960, 90):
            cv2.line(frame, (x, 30), (x, 510), (200, 220, 200), 2)
        for x1, y1, x2, y2 in demo_boxes(self.index):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 160, 40), -1)
        cv2.putText(
            frame,
            "SIMULATED DEMO - NOT GAME FOOTAGE",
            (45, 525),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        timestamp = self.index / self.fps
        self.index += 1
        return True, frame, timestamp

    def release(self):
        pass


def demo_boxes(index):
    shift = int(30 * np.sin(index / 15))
    return [
        (
            180 + col * 80 + shift,
            140 + row * 130,
            200 + col * 80 + shift,
            185 + row * 130,
        )
        for row in range(2)
        for col in range(6)
    ]


class DemoDetector:
    def process(self, frame):
        # Segment known synthetic colored rectangles, not trained person inference.
        mask = cv2.inRange(frame, np.array([215, 155, 35]), np.array([225, 165, 45]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = sorted(
            [cv2.boundingRect(c) for c in contours], key=lambda b: (b[1], b[0])
        )
        return [
            dict(
                track_id=i + 1,
                bbox_xyxy=[x, y, x + w, y + h],
                confidence=1.0,
                category="simulated_person",
            )
            for i, (x, y, w, h) in enumerate(boxes)
        ]

    def reset(self):
        pass


class LiveRuntime:
    def __init__(
        self, config, capture_factory, detector_factory, feed=None, clock=time.time
    ):
        self.config = config
        self.learner = None
        self.capture_factory, self.detector_factory, self.feed = (
            capture_factory,
            detector_factory,
            feed,
        )
        self.clock = clock
        self.state = GameState(
            config["game_id"],
            config["delay_seconds"],
            config["stale_after"],
            config["history_capacity"],
        )
        self.frames = queue.Queue(maxsize=2)
        self.events = queue.Queue(maxsize=256)
        self.observations = queue.Queue(maxsize=2)
        self.controls = queue.Queue(maxsize=16)
        self.stop = threading.Event()
        self.capture_done = threading.Event()
        self.inference_done = threading.Event()
        self.lock = threading.Lock()
        self.preview = None
        self.snapshot_value = {}
        self.stats = dict(
            frames_captured=0,
            frames_processed=0,
            frames_dropped=0,
            observations_dropped=0,
            capture_queue_depth=0,
            event_queue_depth=0,
            processing_fps=0.0,
            inference_p95_ms=None,
        )
        self.failure = False
        self.running = False
        self.threads = []
        self.started = None
        self.latencies = deque(maxlen=300)

    def publish(self, record):
        while not self.stop.is_set():
            try:
                self.events.put(record, timeout=0.1)
                return
            except queue.Full:
                continue

    def error(self, worker, exception):
        self.failure = True
        # No exception repr: URLs, bearer credentials or provider responses must
        # not enter dashboard/session logs. Exception class is enough to triage.
        self.publish(
            dict(
                kind="error",
                message=f"{worker}: {type(exception).__name__}; see setup/contract and restart if needed",
            )
        )

    def capture_worker(self):
        source = None
        try:
            source = self.capture_factory()
            health = FrameHealth()
            period = 1 / self.config["capture_fps"]
            if hasattr(source, "fps"):
                period = max(period, 1 / source.fps)
            deadline = time.monotonic()
            index = 0
            while not self.stop.is_set():
                ok, image, source_time = source.read()
                if not ok:
                    break
                captured = self.clock()
                item = CapturedFrame(
                    index,
                    captured,
                    source_time,
                    image,
                    health.update(image, time.monotonic()),
                )
                if self.learner and item.health == "ok" and self.state.mode == "live":
                    self.learner.offer(item.image, time.monotonic())
                dropped = put_latest(self.frames, item)
                with self.lock:
                    self.stats["frames_captured"] += 1
                    self.stats["frames_dropped"] += dropped
                index += 1
                deadline += period
                self.stop.wait(max(0, deadline - time.monotonic()))
                # Avoid a catch-up burst after a blocked capture operation.
                deadline = max(deadline, time.monotonic())
        except Exception as exc:
            self.error("capture", exc)
        finally:
            try:
                if source is not None:
                    source.release()
            except Exception as exc:
                self.error("capture cleanup", exc)
            finally:
                self.capture_done.set()

    def inference_worker(self):
        try:
            detector = self.detector_factory()
            trails, cuts = Trajectories(), CutDetector(self.config["cut_threshold"])
            segment = 0
            while not self.stop.is_set():
                try:
                    item = self.frames.get(timeout=0.1)
                except queue.Empty:
                    if self.capture_done.is_set():
                        break
                    continue
                tick = time.monotonic()
                cut = self.config["camera"] == "broadcast" and cuts.update(item.image)
                if cut or item.health != "ok":
                    detector.reset()
                    trails.clear()
                    segment += 1
                detections = detector.process(item.image) if item.health == "ok" else []
                trails.update(detections)
                latency = (time.monotonic() - tick) * 1000
                observation = dict(
                    frame_index=item.index,
                    captured_at=item.captured_at,
                    source_seconds=item.source_seconds,
                    processed_at=self.clock(),
                    inference_ms=latency,
                    queue_wait_ms=max(
                        0, (self.clock() - item.captured_at) * 1000 - latency
                    ),
                    capture_to_processed_ms=max(
                        0, (self.clock() - item.captured_at) * 1000
                    ),
                    health=item.health,
                    segment_id=segment,
                    cut=cut,
                    width=item.image.shape[1],
                    height=item.image.shape[0],
                    detections=detections,
                )
                with self.lock:
                    preview_fps = (self.stats["frames_processed"] + 1) / max(
                        0.001, time.monotonic() - self.started
                    )
                annotated = draw(
                    item.image, detections, trails, preview_fps, latency, segment
                )
                if annotated.shape[1] > 960:
                    annotated = cv2.resize(
                        annotated,
                        (960, int(annotated.shape[0] * 960 / annotated.shape[1])),
                    )
                ok, jpeg = cv2.imencode(
                    ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75]
                )
                if not ok:
                    raise RuntimeError("Preview encoding failed")
                self.latencies.append(latency)
                with self.lock:
                    self.preview = jpeg.tobytes()
                    self.stats["frames_processed"] += 1
                    self.stats["processing_fps"] = self.stats["frames_processed"] / max(
                        0.001, time.monotonic() - self.started
                    )
                    self.stats["inference_p95_ms"] = float(
                        np.percentile(self.latencies, 95)
                    )
                    self.stats["observations_dropped"] += put_latest(
                        self.observations,
                        dict(kind="observation", observation=observation),
                    )
        except Exception as exc:
            self.error("inference", exc)
        finally:
            self.inference_done.set()

    def feed_worker(self):
        try:
            if self.feed is None:
                self.publish(dict(kind="status", status="not_configured"))
                return
            failures = 0
            while not self.stop.is_set():
                try:
                    events = self.feed.poll()
                    received = self.clock()
                    for event in events:
                        self.publish(
                            dict(
                                kind="event", event=event.to_dict(), arrived_at=received
                            )
                        )
                    self.publish(dict(kind="status", status="connected"))
                    failures = 0
                except Exception as exc:
                    # An unavailable feed must not crash perception; retry with
                    # bounded exponential backoff and visible degraded status.
                    failures += 1
                    self.publish(
                        dict(kind="status", status=f"retrying ({type(exc).__name__})")
                    )
                self.stop.wait(
                    min(15, self.config["poll_seconds"] * 2 ** min(failures, 5))
                )
        finally:
            if self.feed is not None:
                try:
                    self.feed.close()
                except Exception as exc:
                    self.error("feed cleanup", exc)

    def get_snapshot(self):
        with self.lock:
            return self.snapshot_value

    def get_preview(self):
        with self.lock:
            return self.preview

    def submit_control(self, control):
        try:
            self.controls.put_nowait(control)
            return True
        except queue.Full:
            return False

    def update_snapshot(self, now):
        value = dict(
            demo=self.config["demo"],
            source=self.config["source"],
            running=self.running,
            state=self.state.snapshot(now),
        )
        with self.lock:
            self.snapshot_value = value

    def apply_and_record(self, record, journal):
        if self.state.apply(record):
            journal.write(record)

    def drain(self, channel, journal):
        # Queue capacities bound each drain, even under sustained input.
        for _ in range(channel.maxsize):
            try:
                record = channel.get_nowait()
            except queue.Empty:
                break
            self.apply_and_record(record, journal)

    def run(self, output, duration=None, max_frames=None, on_start=None):
        with closing(Journal(output, self.config)) as journal:
            return self._run(journal, duration, max_frames, on_start)

    def _run(self, journal, duration, max_frames, on_start):
        self.started = time.monotonic()
        self.running = True
        self.apply_and_record(
            dict(
                kind="control",
                mode=self.config["mode"],
                delay_seconds=self.config["delay_seconds"],
            ),
            journal,
        )
        self.update_snapshot(self.clock())
        try:
            if on_start:
                on_start()
            if self.learner:
                self.learner.thread.start()
            for name, worker in [
                ("capture", self.capture_worker),
                ("inference", self.inference_worker),
                ("feed", self.feed_worker),
            ]:
                thread = threading.Thread(target=worker, name=name, daemon=True)
                self.threads.append(thread)
                thread.start()
            while True:
                if self.learner:
                    self.stats.update(self.learner.stats)
                    if self.learner.error:
                        break
                self.drain(self.events, journal)
                for _ in range(self.controls.maxsize):
                    try:
                        control = self.controls.get_nowait()
                    except queue.Empty:
                        break
                    self.apply_and_record(dict(kind="control", **control), journal)
                self.drain(self.observations, journal)
                with self.lock:
                    metrics = dict(
                        self.stats,
                        capture_queue_depth=self.frames.qsize(),
                        event_queue_depth=self.events.qsize(),
                    )
                self.apply_and_record(dict(kind="metrics", metrics=metrics), journal)
                self.update_snapshot(self.clock())
                if self.inference_done.is_set() or self.failure:
                    break
                if duration is not None and time.monotonic() - self.started >= duration:
                    break
                if max_frames is not None and metrics["frames_processed"] >= max_frames:
                    break
                self.stop.wait(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop.set()
            for thread in self.threads:
                thread.join(timeout=4)
                if thread.is_alive():
                    self.failure = True
                    self.apply_and_record(
                        dict(kind="error", message=f"{thread.name}: shutdown timeout"),
                        journal,
                    )
            if self.learner and self.learner.thread.ident is not None:
                try:
                    self.learner.close()
                except RuntimeError:
                    self.failure = True
                    self.apply_and_record(
                        dict(
                            kind="error",
                            message=f"Training failed: {type(self.learner.error).__name__}",
                        ),
                        journal,
                    )
                self.stats.update(self.learner.stats)
            self.drain(self.events, journal)
            self.drain(self.observations, journal)
            with self.lock:
                metrics = dict(
                    self.stats,
                    capture_queue_depth=self.frames.qsize(),
                    event_queue_depth=self.events.qsize(),
                )
            self.apply_and_record(dict(kind="metrics", metrics=metrics), journal)
            self.running = False
            self.apply_and_record(dict(kind="status", status="stopped"), journal)
            final_record = journal.write(dict(kind="end", failed=self.failure))
            self.update_snapshot(final_record["recorded_at"])
        return self.get_snapshot()

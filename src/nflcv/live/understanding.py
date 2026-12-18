"""Measured visual summaries and cautious football context, without invented labels."""

import math


class VisualSummary:
    def __init__(self):
        self.previous = None

    def update(self, observation):
        detections = observation["detections"]
        current = {}
        for detection in detections:
            identity = detection["track_id"]
            if identity is not None:
                x1, y1, x2, y2 = detection["bbox_xyxy"]
                current[identity] = ((x1 + x2) / 2, y2)
        speeds = []
        if self.previous is not None:
            before, points = self.previous
            elapsed = observation["captured_at"] - before["captured_at"]
            if (
                elapsed > 0
                and observation["segment_id"] == before["segment_id"]
                and observation["health"] == before["health"] == "ok"
            ):
                for identity in current.keys() & points.keys():
                    speeds.append(
                        math.dist(current[identity], points[identity]) / elapsed
                    )
        self.previous = (observation, current)
        return dict(
            person_count=len(detections),
            tracked_person_count=len(current),
            mean_confidence=sum(d["confidence"] for d in detections) / len(detections)
            if detections
            else None,
            mean_image_speed_px_per_second=sum(speeds) / len(speeds)
            if speeds
            else None,
            motion_track_count=len(speeds),
            limitations="Person detections, not identified players; image motion includes camera motion.",
        )


def football_context(alignment):
    event = alignment["event"]
    if event is None:
        return dict(status="unknown", description="Awaiting aligned game evidence")
    down = event.get("down")
    yards = event.get("yards_to_go")
    situation = f"Period {event['period']}, {event['clock']}"
    if down is not None and yards is not None:
        situation += f", down {down} and {yards:g}"
    return dict(
        status="structured_event_context",
        description=situation,
        source_event_id=event["event_id"],
        source_revision=event["revision"],
        visual_play_recognition="not_trained",
        predictions="not_enabled",
    )

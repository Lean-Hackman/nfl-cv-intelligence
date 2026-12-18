import cv2
import numpy as np


def draw(frame, detections, trails, fps, latency_ms, segment):
    output = frame.copy()
    for d in detections:
        x1, y1, x2, y2 = map(int, d['bbox_xyxy'])
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(output, f"person {d['track_id']} {d['confidence']:.2f}",
                    (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
    for points in trails.points.values():
        if len(points) > 1:
            cv2.polylines(output, [np.array(points, dtype=np.int32)], False, (255, 180, 0), 2)
            cv2.arrowedLine(output, points[-2], points[-1], (0, 255, 255), 2)
    cv2.putText(output, f"{fps:.1f} FPS | {latency_ms:.1f} ms | people {len(detections)} | segment {segment}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
    return output

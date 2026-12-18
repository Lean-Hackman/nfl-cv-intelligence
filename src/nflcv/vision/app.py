import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time


def parser():
    p = argparse.ArgumentParser(description='NFL Vision v0.1: person detection and temporary tracking IDs')
    p.add_argument('--source', choices=['screen', 'video'], default='screen')
    p.add_argument('--path', type=Path)
    p.add_argument('--camera', choices=['all22', 'broadcast'], default='all22')
    p.add_argument('--monitor', type=int, default=1)
    p.add_argument('--model', default='yolo11n.pt')
    p.add_argument('--device', default='auto', help='auto, cpu, or CUDA device index')
    p.add_argument('--confidence', type=float, default=.25)
    p.add_argument('--image-size', type=int, default=960)
    p.add_argument('--cut-threshold', type=float, default=.45)
    p.add_argument('--output', type=Path, default=Path('runs/observations.jsonl'))
    p.add_argument('--headless', action='store_true')
    p.add_argument('--max-frames', type=int)
    p.add_argument('--doctor', action='store_true', help='Check environment and execute a device tensor operation')
    return p


def runtime(device):
    import torch

    selected = ('0' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    if selected != 'cpu' and not selected.isdigit():
        raise ValueError('--device must be auto, cpu, or a nonnegative CUDA index')
    target = 'cpu' if selected == 'cpu' else f'cuda:{selected}'
    # Actual operation catches incompatible CUDA builds, not just driver presence.
    value = (torch.ones(4, device=target) * 2).sum().item()
    print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, device=target,
                          gpu=None if selected == 'cpu' else torch.cuda.get_device_name(int(selected)),
                          tensor_check=value)))
    return selected


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not 0 < args.confidence <= 1 or not 0 < args.cut_threshold <= 1:
        p.error('confidence and cut-threshold must be in (0, 1]')
    if args.image_size <= 0 or (args.max_frames is not None and args.max_frames <= 0):
        p.error('image-size and max-frames must be positive')
    if args.source == 'video' and args.path is None and not args.doctor:
        p.error('--source video requires --path')
    device = runtime(args.device)
    import cv2
    from nflcv.vision.capture import ScreenCapture, VideoFile
    from nflcv.vision.detector import PlayerDetector
    from nflcv.vision.overlay import draw
    from nflcv.vision.tracking import CutDetector, Trajectories
    if args.doctor:
        import mss
        import ultralytics
        print(json.dumps(dict(opencv=cv2.__version__, ultralytics=ultralytics.__version__,
                              screen_capture=bool(mss.mss))))
        return
    detector = PlayerDetector(args.model, device, args.confidence, args.image_size)
    trails, cuts = Trajectories(), CutDetector(args.cut_threshold)
    segment = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidentally overwriting a previous benchmark.
    with ExitStack() as stack:
        output = stack.enter_context(args.output.open('x', encoding='utf-8'))
        source = VideoFile(args.path) if args.source == 'video' else ScreenCapture(args.monitor)
        stack.callback(source.release)
        if not args.headless:
            stack.callback(cv2.destroyAllWindows)
        index, latencies = 0, []
        started = time.perf_counter()
        while args.max_frames is None or index < args.max_frames:
            tick = time.perf_counter()
            ok, frame, timestamp = source.read()
            if not ok:
                break
            cut = args.camera == 'broadcast' and cuts.update(frame)
            if cut:
                detector.reset()
                trails.clear()
                segment += 1
            detections = detector.process(frame)
            trails.update(detections)
            latency = (time.perf_counter() - tick) * 1000
            latencies.append(latency)
            fps = (index + 1) / (time.perf_counter() - started)
            record = dict(schema_version=1, frame_index=index, timestamp_seconds=timestamp,
                          camera=args.camera, segment_id=segment, cut=cut,
                          width=frame.shape[1], height=frame.shape[0],
                          latency_ms=latency, processing_fps=fps, detections=detections)
            output.write(json.dumps(record, allow_nan=False) + '\n')
            if not args.headless:
                cv2.imshow('NFL Vision - original', frame)
                cv2.imshow('NFL Vision - perception', draw(frame, detections, trails, fps, latency, segment))
                key = cv2.waitKey(1) & 0xff
                if key == ord('q'):
                    break
                if key == ord('r'):
                    detector.reset()
                    trails.clear()
                    segment += 1
            index += 1
        import numpy as np
        print(json.dumps(dict(frames=len(latencies), elapsed_seconds=time.perf_counter() - started,
                              latency_p50_ms=float(np.median(latencies)) if latencies else None,
                              latency_p95_ms=float(np.percentile(latencies, 95)) if latencies else None,
                              output=str(args.output))))


if __name__ == '__main__':
    main()

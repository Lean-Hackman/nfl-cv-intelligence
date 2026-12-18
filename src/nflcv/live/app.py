"""Local-first live observer. No provider or inference is silently simulated."""

import argparse
import json
import math
import os
from pathlib import Path


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite number")
    return number


def region(value):
    try:
        values = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Use left,top,width,height in monitor-relative pixels"
        ) from exc
    if len(values) != 4 or min(values[:2]) < 0 or min(values[2:]) <= 0:
        raise argparse.ArgumentTypeError(
            "Use nonnegative left/top and positive width/height"
        )
    return values


def parser():
    p = argparse.ArgumentParser(
        description="Observe browser playback and ingest timestamped game events concurrently"
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="Explicit synthetic frames, detections and events; no GPU needed",
    )
    p.add_argument(
        "--replay",
        type=Path,
        help="Replay a recorded state journal and print final state; no capture/inference",
    )
    p.add_argument(
        "--game-id", help="Exactly match game_id in the event provider contract"
    )
    p.add_argument("--source", choices=["screen", "video"], default="screen")
    p.add_argument("--path", type=Path)
    p.add_argument("--monitor", type=int, default=1)
    p.add_argument(
        "--list-monitors",
        action="store_true",
        help="List native display capture coordinates and exit",
    )
    p.add_argument(
        "--select-region",
        action="store_true",
        help="Drag the browser playback rectangle in a native selector",
    )
    p.add_argument(
        "--list-games",
        action="store_true",
        help="List games from the public ESPN scoreboard and exit",
    )
    p.add_argument(
        "--date", help="ESPN scoreboard date YYYYMMDD; defaults to current scoreboard"
    )
    p.add_argument(
        "--region",
        type=region,
        help="Playback rectangle: left,top,width,height relative to selected display",
    )
    p.add_argument(
        "--camera",
        choices=["all22", "broadcast"],
        default="broadcast",
        help="Footage angle, not physical camera",
    )
    feed = p.add_mutually_exclusive_group()
    feed.add_argument(
        "--events-file", type=Path, help="Tail append-only normalized JSONL events"
    )
    feed.add_argument("--events-url", help="Poll a normalized JSON array endpoint")
    feed.add_argument(
        "--espn",
        action="store_true",
        help="Best-effort public scoreboard snapshots; minimum poll interval 10 seconds",
    )
    p.add_argument(
        "--token-env",
        default="NFLCV_FEED_TOKEN",
        help="Environment variable holding optional bearer credential",
    )
    p.add_argument("--poll-seconds", type=positive, default=1.0)
    p.add_argument("--capture-fps", type=positive, default=15.0)
    p.add_argument(
        "--delay-seconds",
        type=float,
        help="Manually measured browser delay from provider event_time; unknown by default",
    )
    p.add_argument(
        "--mode",
        choices=["unknown", "live", "replay", "paused", "advertisement"],
        default="unknown",
    )
    p.add_argument("--stale-after", type=positive, default=30.0)
    p.add_argument("--history-capacity", type=int, default=10000)
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--image-size", type=int, default=960)
    p.add_argument("--confidence", type=float, default=0.25)
    p.add_argument("--cut-threshold", type=float, default=0.45)
    p.add_argument("--output", type=Path, default=Path("runs/live-session.jsonl"))
    p.add_argument(
        "--duration", type=positive, help="Stop after this many wall-clock seconds"
    )
    p.add_argument(
        "--max-frames", type=int, help="Stop after at least this many processed frames"
    )
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--learn",
        type=Path,
        help="Train a masked image encoder on live pixels and write a .pt checkpoint",
    )
    p.add_argument("--resume-learning", action="store_true")
    p.add_argument("--learn-device", default="cpu", help="cpu or cuda:0")
    p.add_argument("--no-dashboard", action="store_true")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.replay:
        from nflcv.live.session import replay

        print(json.dumps(replay(args.replay), indent=2, allow_nan=False))
        return 0
    if args.list_monitors:
        from nflcv.live.desktop import list_monitors

        print(json.dumps(list_monitors(), indent=2))
        return 0
    if args.list_games:
        from nflcv.live.espn import games, scoreboard_url
        from nflcv.live.feeds import HTTPFeed

        print(
            json.dumps(games(HTTPFeed(scoreboard_url(args.date)).payload()), indent=2)
        )
        return 0
    if args.select_region and (args.demo or args.source != "screen" or args.region):
        p.error(
            "--select-region requires screen input and cannot combine with --region or --demo"
        )
    if not args.demo and not args.game_id:
        p.error("--game-id is required for real observation")
    if args.demo and (args.events_file or args.events_url or args.path or args.espn):
        p.error("--demo cannot mix simulated data with real input sources")
    if not args.demo and args.source == "video" and args.path is None:
        p.error("--source video requires --path")
    if args.history_capacity < 1 or args.image_size < 32 or args.monitor < 1:
        p.error(
            "history-capacity and monitor must be positive; image-size must be at least 32"
        )
    if args.max_frames is not None and args.max_frames <= 0:
        p.error("max-frames must be positive")
    if not 0 <= args.port <= 65535:
        p.error("port must be 0–65535 (0 chooses an available port)")
    if not 0 < args.confidence <= 1 or not 0 < args.cut_threshold <= 1:
        p.error("confidence and cut-threshold must be in (0, 1]")
    if args.capture_fps > 240 or args.poll_seconds < 0.1:
        p.error("capture-fps must be at most 240 and poll-seconds at least 0.1")
    if args.espn:
        from nflcv.live.espn import scoreboard_url

        scoreboard_url(args.date)
        args.poll_seconds = max(10.0, args.poll_seconds)
    if args.select_region:
        from nflcv.live.desktop import select_region

        args.region = select_region(args.monitor)
        print(
            "Playback capture region: " + ",".join(str(value) for value in args.region),
            flush=True,
        )
    from nflcv.live.sync import validate_control

    control = validate_control(
        dict(
            mode="live" if args.demo else args.mode,
            delay_seconds=0.0 if args.demo else args.delay_seconds,
        )
    )
    from nflcv.live.feeds import DemoFeed, HTTPFeed, JSONLTail
    from nflcv.live.runtime import DemoCapture, DemoDetector, LiveRuntime
    import time

    if args.demo:
        capture_factory, detector_factory = DemoCapture, DemoDetector
        feed = DemoFeed(args.game_id or "demo-game", time.time())
    else:
        from nflcv.vision.capture import ScreenCapture, VideoFile
        from nflcv.vision.detector import PlayerDetector
        from nflcv.vision.app import runtime

        device = runtime(args.device)
        capture_factory = (
            (lambda: ScreenCapture(args.monitor, args.region))
            if args.source == "screen"
            else (lambda: VideoFile(args.path))
        )

        def detector_factory():
            return PlayerDetector(args.model, device, args.confidence, args.image_size)

        from nflcv.live.espn import ESPNFeed

        feed = (
            ESPNFeed(args.game_id, args.date)
            if args.espn
            else JSONLTail(args.events_file)
            if args.events_file
            else HTTPFeed(args.events_url, os.environ.get(args.token_env))
            if args.events_url
            else None
        )
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for package in ("numpy", "opencv-python", "torch", "ultralytics", "mss"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    config = dict(
        environment=versions,
        monitor=args.monitor,
        region=args.region,
        device="simulated" if args.demo else device,
        event_source="simulated"
        if args.demo
        else "espn_scoreboard"
        if args.espn
        else "jsonl_tail"
        if args.events_file
        else "http_snapshot"
        if args.events_url
        else "none",
        game_id=args.game_id or "demo-game",
        demo=args.demo,
        source="simulated" if args.demo else args.source,
        camera=args.camera,
        capture_fps=args.capture_fps,
        poll_seconds=args.poll_seconds,
        stale_after=args.stale_after,
        history_capacity=args.history_capacity,
        cut_threshold=args.cut_threshold,
        model="simulated" if args.demo else args.model,
        image_size=args.image_size,
        confidence=args.confidence,
        **control,
    )
    engine = LiveRuntime(config, capture_factory, detector_factory, feed)
    if args.resume_learning and not args.learn:
        p.error("--resume-learning requires --learn")
    if args.learn:
        if args.learn.suffix != ".pt" or args.learn.resolve() in {
            args.output.resolve(),
            Path(args.model).resolve(),
        }:
            p.error("Choose a separate .pt checkpoint for learning")
        if not args.demo and args.mode != "live":
            p.error(
                "Set --mode live to enable sampling, then mark pauses and replays in the dashboard"
            )
        from nflcv.live.learning import Learner

        config["learning"] = "masked-v1"
        engine.learner = Learner(
            args.learn,
            config["game_id"],
            args.demo,
            args.learn_device,
            args.resume_learning,
        )
    dashboard = None
    try:
        if not args.no_dashboard:
            from nflcv.live.dashboard import Dashboard

            dashboard = Dashboard(
                args.port,
                engine.get_snapshot,
                engine.get_preview,
                engine.submit_control,
            )
            print(f"Dashboard: {dashboard.url}", flush=True)
        print(
            "SIMULATED DEMO"
            if args.demo
            else "REAL observation: feed "
            + ("configured" if feed else "NOT configured"),
            flush=True,
        )
        result = engine.run(
            args.output,
            args.duration,
            args.max_frames,
            on_start=dashboard.start if dashboard else None,
        )
        print(json.dumps(result, allow_nan=False))
        return 1 if engine.failure else 0
    finally:
        if dashboard:
            dashboard.close()


if __name__ == "__main__":
    raise SystemExit(main())

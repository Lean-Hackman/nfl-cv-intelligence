"""Local HTTP integration. No internet or provider subscription required."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from nflcv.live.dashboard import Dashboard
from nflcv.live.feeds import HTTPFeed


@contextmanager
def provider():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/events")
                self.end_headers()
                return
            body = json.dumps(
                [
                    dict(
                        event_id="1",
                        game_id="g1",
                        revision=0,
                        event_time=100,
                        period=1,
                        clock="15:00",
                        home_team="HOME",
                        away_team="AWAY",
                        home_score=0,
                        away_score=0,
                    )
                ]
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_http_feed_and_redirect_credentials():
    with provider() as (base, seen):
        assert HTTPFeed(base + "/events", "test-token").poll()[0].game_id == "g1"
        assert seen == [("/events", "Bearer test-token")]
        with pytest.raises(HTTPError):
            HTTPFeed(base + "/redirect", "test-token").poll()
        assert seen[-1] == ("/redirect", "Bearer test-token")
        assert len(seen) == 2


def test_dashboard_assets_snapshot_preview_and_control():
    controls = []
    dashboard = Dashboard(
        0,
        lambda: dict(running=True, state={}),
        lambda: b"jpeg-test",
        lambda value: controls.append(value) or True,
    )
    dashboard.start()
    try:
        with urlopen(dashboard.url, timeout=3) as response:
            html = response.read().decode()
            assert (
                "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
            )
        token = re.search(r'name="control-token" content="([^"]+)"', html).group(1)
        for path in ["/app.js", "/style.css"]:
            with urlopen(dashboard.url + path, timeout=3) as response:
                assert response.status == 200 and response.read()
        with urlopen(dashboard.url + "/api/state", timeout=3) as response:
            assert json.load(response)["running"] is True
        with urlopen(dashboard.url + "/api/preview", timeout=3) as response:
            assert response.read() == b"jpeg-test"
        body = json.dumps(dict(mode="live", delay_seconds=20)).encode()
        request = Request(
            dashboard.url + "/api/control",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as rejected:
            urlopen(request, timeout=3)
        assert rejected.value.code == 403 and not controls
        request.add_header("X-Control-Token", token)
        with urlopen(request, timeout=3) as response:
            assert response.status == 202
        assert controls == [dict(mode="live", delay_seconds=20)]
        request = Request(
            dashboard.url + "/api/control",
            data=b'{"mode":"live","delay_seconds":NaN}',
            headers={"Content-Type": "application/json", "X-Control-Token": token},
        )
        with pytest.raises(HTTPError) as rejected:
            urlopen(request, timeout=3)
        assert rejected.value.code == 400
    finally:
        dashboard.close()
    assert not dashboard.thread.is_alive()


def test_full_live_dashboard_control_and_journal_roundtrip(tmp_path):
    import time
    from nflcv.live.runtime import DemoCapture, DemoDetector, LiveRuntime
    from nflcv.live.feeds import DemoFeed
    from nflcv.live.session import replay

    config = dict(
        game_id="demo",
        delay_seconds=0.0,
        mode="live",
        demo=True,
        source="simulated",
        stale_after=30.0,
        history_capacity=100,
        capture_fps=20.0,
        poll_seconds=0.1,
        camera="broadcast",
        cut_threshold=0.45,
    )
    runtime = LiveRuntime(
        config, DemoCapture, DemoDetector, DemoFeed("demo", time.time())
    )
    dashboard = Dashboard(
        0, runtime.get_snapshot, runtime.get_preview, runtime.submit_control
    )
    output = tmp_path / "live.jsonl"
    results = []
    worker = threading.Thread(
        target=lambda: results.append(
            runtime.run(output, duration=1.5, on_start=dashboard.start)
        )
    )
    worker.start()
    try:
        deadline = time.monotonic() + 3
        while not runtime.get_snapshot().get("state", {}).get("observation"):
            if not worker.is_alive() or time.monotonic() > deadline:
                pytest.fail("Live runtime failed to publish an observation")
            time.sleep(0.02)
        with urlopen(dashboard.url, timeout=3) as response:
            token = re.search(
                r'name="control-token" content="([^"]+)"', response.read().decode()
            ).group(1)
        with urlopen(dashboard.url + "/api/state", timeout=3) as response:
            assert json.load(response)["state"]["observation"]["detections"]
        with urlopen(dashboard.url + "/api/preview", timeout=3) as response:
            assert response.read().startswith(b"\xff\xd8")
        request = Request(
            dashboard.url + "/api/control",
            data=json.dumps(dict(mode="replay", delay_seconds=0)).encode(),
            headers={"Content-Type": "application/json", "X-Control-Token": token},
        )
        with urlopen(request, timeout=3) as response:
            assert response.status == 202
        worker.join(timeout=4)
        assert not worker.is_alive()
        state = results[0]["state"]
        assert state["alignment"]["event"] is None
        assert state["playback_mode"] == "replay"
        assert replay(output)["state"] == state
        assert state["metrics"]["frames_processed"] > 0
        assert all(not thread.is_alive() for thread in runtime.threads)
    finally:
        runtime.stop.set()
        worker.join(timeout=4)
        dashboard.close()

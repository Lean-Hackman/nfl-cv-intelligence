"""Local-only dashboard: immutable snapshots and authenticated queued controls."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
from urllib.parse import urlsplit

from nflcv.live.sync import validate_control

HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="control-token" content="TOKEN"><title>NFL live observer</title>
<link rel="stylesheet" href="/style.css"><script src="/app.js" defer></script></head>
<body><header><div><span class="eyebrow">NFL CV INTELLIGENCE</span><h1>Live game observer</h1></div>
<div id="connection" role="status">Connecting…</div></header>
<main><section class="viewer"><div class="section-title"><h2>Browser observation</h2><span id="source"></span></div>
<img id="preview" alt="Latest processed capture with temporary person tracks">
<p id="preview-note">Waiting for a processed frame.</p></section>
<section class="context"><h2>Aligned game context</h2><p id="alignment" class="badge">Unknown</p>
<div id="score" class="score">—</div><p id="clock"></p><p id="play"></p>
<p class="muted">Alignment uses a manually supplied playback delay. It does not read the scoreboard or recognize replays automatically.</p>
<h3>Playback controls</h3><form id="controls"><label>Playback state<select id="mode"><option>unknown</option><option>live</option><option>replay</option><option>paused</option><option>advertisement</option></select></label>
<label>Video delay behind event time (seconds)<input id="delay" type="number" min="0" max="3600" step="0.1" placeholder="Unknown"></label>
<button>Apply alignment</button><p id="control-status" role="status"></p></form></section>
<section class="metrics"><h2>Runtime health</h2><div id="metrics" class="grid"></div></section>
<section><h2>Latest structured feed update</h2><p class="muted">May be ahead of browser playback. This panel is separate from aligned context.</p><pre id="feed">Waiting…</pre></section>
<section><h2>Recent issues</h2><pre id="errors">None</pre></section></main>
<footer>Temporary person IDs and image coordinates · no player identity or football intelligence claims</footer></body></html>"""

CSS = """*{box-sizing:border-box}body{margin:0;background:#0b1220;color:#e6edf6;font:15px/1.55 system-ui,sans-serif}header,main,footer{max-width:1400px;margin:auto;padding:24px}header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #26334a}.eyebrow{font-size:11px;letter-spacing:.18em;color:#65d4c2}h1{margin:4px 0;font-size:28px}h2{font-size:17px;margin-top:0}h3{font-size:15px}.muted,footer{color:#9cadc5;font-size:13px}main{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(280px,1fr);gap:20px}section{padding:22px;border:1px solid #29364e;border-radius:14px;background:#111d30}.section-title{display:flex;justify-content:space-between;gap:16px}#preview{display:block;width:100%;min-height:180px;object-fit:contain;background:#080d16;border-radius:8px}#source,.badge{font-size:12px;color:#65d4c2}.score{font-size:27px;font-weight:650}label{display:block;font-size:13px;margin:12px 0}select,input,button{display:block;width:100%;padding:10px;border-radius:7px;margin-top:6px;border:1px solid #435572;background:#0c1525;color:#e6edf6}button{background:#65d4c2;color:#092126;font-weight:700;cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}p{overflow-wrap:anywhere}.metrics{grid-column:1/-1}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}.metric{padding:12px;border-radius:8px;background:#19283e}.metric b{display:block;font-size:18px}.metric span{color:#9cadc5;font-size:12px}#connection{color:#65d4c2}@media(max-width:850px){main{grid-template-columns:1fr}header{align-items:flex-start;gap:12px}h1{font-size:23px}}"""

JS = """const el=id=>document.getElementById(id);let initialized=false,previewURL=null,lastFrame=null,pendingControl=null;
function text(id,value){el(id).textContent=value??'—'}
function metric(label,value){const d=document.createElement('div');d.className='metric';const b=document.createElement('b'),s=document.createElement('span');b.textContent=value??'—';s.textContent=label;d.append(b,s);return d}
async function refresh(){try{const response=await fetch('/api/state',{cache:'no-store'});if(!response.ok)throw Error('State unavailable');const data=await response.json(),s=data.state,o=s.observation,m=s.metrics,a=s.alignment,e=a.event;
text('connection',data.running?'Observing':'Session stopped');text('source',data.demo?'SIMULATED DEMO':data.source);text('alignment',a.status+' · '+a.confidence);text('score',e?`${e.away_team} ${e.away_score} — ${e.home_score} ${e.home_team}`:'Awaiting aligned evidence');text('clock',e?`Period ${e.period} · ${e.clock}`:'');text('play',e?s.football_context.description+' · '+e.description:'');text('feed',s.latest_feed_event?JSON.stringify(s.latest_feed_event,null,2):'No event received');text('errors',s.errors.join('\\n')||'None');text('preview-note',o?`${o.detections.length} people · segment ${o.segment_id} · capture ${o.health}`:'Waiting for a processed frame.');
const age=v=>v==null?'—':v.toFixed(2)+' s';el('metrics').replaceChildren(...[['Frame age',age(s.frame_age_seconds)],['Feed age',age(s.feed_age_seconds)],['Feed status',s.provider_status+(s.feed_stale?' / stale':'')],['Processing FPS',m.processing_fps?.toFixed(1)],['Inference p95',m.inference_p95_ms==null?'—':m.inference_p95_ms.toFixed(1)+' ms'],['Dropped capture frames',m.frames_dropped],['Capture queue',m.capture_queue_depth],['Event queue',m.event_queue_depth],['History evicted',s.history_evicted],['Training steps',m.training_steps],['Masked loss',m.masked_loss?.toFixed(5)],['Training drops',m.training_drops]].map(([k,v])=>metric(k,v)));
if(pendingControl&&s.playback_mode===pendingControl.mode&&s.delay_seconds===pendingControl.delay_seconds){text('control-status','Applied');pendingControl=null}
if(!initialized){el('mode').value=s.playback_mode;el('delay').value=s.delay_seconds??'';initialized=true}
if(o&&o.frame_index!==lastFrame){const r=await fetch('/api/preview',{cache:'no-store'});if(r.ok){const url=URL.createObjectURL(await r.blob());el('preview').src=url;if(previewURL)URL.revokeObjectURL(previewURL);previewURL=url;lastFrame=o.frame_index}}
}catch(error){text('connection','Disconnected · retrying')}finally{setTimeout(refresh,500)}}
el('controls').addEventListener('submit',async event=>{event.preventDefault();try{const control={mode:el('mode').value,delay_seconds:el('delay').value===''?null:Number(el('delay').value)};const response=await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json','X-Control-Token':document.querySelector('meta[name="control-token"]').content},body:JSON.stringify(control)});const result=await response.json();if(response.ok)pendingControl=control;text('control-status',response.ok?'Queued; state updates shortly':result.error||'Control queue full')}catch(error){text('control-status','Connection unavailable')}});refresh();"""


class Dashboard:
    def __init__(self, port, get_snapshot, get_preview, submit_control):
        token = secrets.token_urlsafe(32)

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                super().setup()
                self.connection.settimeout(5)

            def valid_host(self):
                port = self.server.server_port
                return self.headers.get("Host") in {
                    f"127.0.0.1:{port}",
                    f"localhost:{port}",
                }

            def log_message(self, *args):
                pass

            def respond(self, status, body, content_type="application/json"):
                if isinstance(body, str):
                    body = body.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'",
                )
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if not self.valid_host():
                    self.respond(403, '{"error":"Local dashboard host required"}')
                    return
                path = urlsplit(self.path).path
                if path == "/":
                    self.respond(
                        200, HTML.replace("TOKEN", token), "text/html; charset=utf-8"
                    )
                elif path == "/style.css":
                    self.respond(200, CSS, "text/css; charset=utf-8")
                elif path == "/app.js":
                    self.respond(200, JS, "text/javascript; charset=utf-8")
                elif path == "/api/state":
                    self.respond(200, json.dumps(get_snapshot(), allow_nan=False))
                elif path == "/api/preview":
                    preview = get_preview()
                    self.respond(200 if preview else 204, preview or b"", "image/jpeg")
                else:
                    self.respond(404, '{"error":"Not found"}')

            def do_POST(self):
                if not self.valid_host():
                    self.respond(403, '{"error":"Local dashboard host required"}')
                    return
                if self.path != "/api/control":
                    self.respond(404, '{"error":"Not found"}')
                    return
                if not secrets.compare_digest(
                    self.headers.get("X-Control-Token", ""), token
                ):
                    self.respond(403, '{"error":"Invalid control token"}')
                    return
                try:
                    if self.headers.get("Content-Type") != "application/json":
                        raise ValueError("Expected application/json")
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 2048:
                        raise ValueError("Invalid control size")
                    control = validate_control(json.loads(self.rfile.read(length)))
                    accepted = submit_control(control)
                    self.respond(
                        202 if accepted else 429, json.dumps({"queued": accepted})
                    )
                except (ValueError, TypeError) as exc:
                    self.respond(400, json.dumps({"error": str(exc)}))

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(
            target=self.server.serve_forever, name="dashboard", daemon=True
        )

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}"

    def start(self):
        self.thread.start()

    def close(self):
        if self.thread.is_alive():
            self.server.shutdown()
            self.thread.join(timeout=3)
        self.server.server_close()

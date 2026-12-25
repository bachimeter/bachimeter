"""The report page, and a small local app that makes one from an uploaded recording."""
from __future__ import annotations

import base64
import io
import json
import os
import secrets
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import soundfile as sf
from scipy.signal import resample_poly

from . import audio, scoring
from .analyze import analyze

HERE = Path(__file__).parent
MAX_UPLOAD = 600 * 1024 * 1024


def page(result: dict, name: str, recording: str | None) -> str:
    """One self-contained HTML file: score, graphs, transcript and the measured audio."""
    return with_score(unscored_page(result, name, recording), result.get("score"))


def as_json(x) -> str:
    return json.dumps(x).replace("<", "\\u003c")


def with_score(html: str, points: dict | None) -> str:
    return html.replace("/*SCORE*/", as_json(points), 1)


def unscored_page(result: dict, name: str, recording: str | None) -> str:
    clip = None
    if recording:
        a = audio.load(recording).cut(result["measured"]["start"], result["measured"]["end"])
        x, sr = a.x, a.sr
        if sr == 44100:
            x, sr = resample_poly(x, 1, 2), 22050
        x = x * (0.9 / max(abs(x).max(), 1e-6))
        buf = io.BytesIO()
        sf.write(buf, x, sr, format="MP3", subtype="MPEG_LAYER_III")
        clip = "data:audio/mpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    data = as_json({"name": name, "result": {k: v for k, v in result.items() if k != "score"}, "audio": clip})
    head, tail = (HERE / "report.html").read_text(encoding="utf-8").split("/*DATA*/")
    return head + data.replace("/*SCORE*/", "") + tail


class App:
    def __init__(self, stt_model="small.en"):
        self.model, self.jobs, self.busy = stt_model, {}, threading.Lock()

    def start(self, path, name, start, end) -> str:
        key = secrets.token_urlsafe(12)
        self.jobs[key] = {"state": "working", "step": "Waiting"}
        threading.Thread(target=self._work, args=(key, path, name, start, end), daemon=True).start()
        return key

    def _work(self, key, path, name, start, end):
        job = self.jobs[key]
        try:
            with self.busy:                         # one recording at a time
                r = analyze(path, start, end, self.model, jobs=min(4, os.cpu_count() or 1),
                            log=lambda m: job.update(step=m))
                job["html"], job["measured"] = unscored_page(r, name, path), (r["features"], r["recording"])
            job["state"] = "done"
        except (ValueError, OSError) as e:
            job.update(state="failed", step=str(e))
        except Exception as e:                      # show it on the page instead of hanging there
            job.update(state="failed", step=f"Unexpected problem: {e}")
            raise
        finally:
            os.unlink(path)


def handler(app: App, port: int):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, kind="application/json"):
            body = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def trusted(self):
            """Only this computer's own page may talk to the app."""
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in hosts and (not origin or urlparse(origin).netloc in hosts):
                return True
            self.close_connection = True
            self.send(403, {"error": "Open the app at its own address."})
            return False

        def do_GET(self):
            if not self.trusted():
                return
            what, _, key = self.path.strip("/").partition("/")
            job = app.jobs.get(key)
            if not what:
                self.send(200, (HERE / "upload.html").read_text(encoding="utf-8"), "text/html")
            elif what == "status" and job:
                self.send(200, {"state": job["state"], "step": job["step"]})
            elif what == "report" and job and "html" in job:
                # Scored on every visit: after a change to rubric.json, reload the page.
                try:
                    self.send(200, with_score(job["html"], scoring.score(*job["measured"])), "text/html")
                except (ValueError, KeyError) as e:
                    self.send(500, f"Check rubric.json: {e}", "text/plain")
            else:
                self.send(404, {"error": "Not found."})

        def do_POST(self):
            if not self.trusted():
                return
            url = urlparse(self.path)
            try:
                size = int(self.headers.get("Content-Length", 0))
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                times = [float(q[k]) if q.get(k) else None for k in ("start", "end")]
            except ValueError:
                self.close_connection = True
                return self.send(400, {"error": "Start and end must be numbers of seconds."})
            if url.path != "/analyze" or not 0 < size <= MAX_UPLOAD:
                self.close_connection = True
                return self.send(400, {"error": "Choose a recording under 600 MB."})
            name = Path(q.get("name", "Recording")).stem[:120] or "Recording"
            with tempfile.NamedTemporaryFile(prefix="bachimeter-", delete=False) as f:
                while size > 0 and (chunk := self.rfile.read(min(size, 1 << 20))):
                    f.write(chunk)
                    size -= len(chunk)
            self.send(200, {"id": app.start(f.name, name, *times)})

    return H


def serve(port=8765, stt_model="small.en", open_browser=True):
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler(App(stt_model), port))
    url = f"http://127.0.0.1:{port}"
    print(f"Bachimeter is running at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

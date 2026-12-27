"""Local web app: python app.py"""
import argparse
import json
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from maze_rl.replay import page, solve, write_video
from maze_rl.sample import carve, draw, encode
from maze_rl.vision import MazeError

MAX_UPLOAD = 30 * 1024 * 1024
last_replay = {}
video_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        body = body if isinstance(body, bytes) else body.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.reply(200, page(), "text/html; charset=utf-8")
        elif url.path == "/sample.png":
            seed = parse_qs(url.query).get("seed", ["0"])[0]
            self.reply(200, encode(draw(carve(18, 14, seed, loops=0.04), 26, 4)), "image/png")
        elif url.path == "/video.mp4" and last_replay:
            with video_lock, tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / "escape.mp4"
                write_video(last_replay["replay"], file)
                body = file.read_bytes()
            self.reply(200, body, "video/mp4")
        else:
            self.reply(404, '{"error": "Not found"}')

    def do_POST(self):
        url = urlparse(self.path)
        size = int(self.headers.get("Content-Length", 0))
        if url.path != "/solve":
            self.close_connection = True
            return self.reply(404, '{"error": "Not found"}')
        if size > MAX_UPLOAD:
            self.close_connection = True
            return self.reply(413, '{"error": "Picture too large (30 MB limit)."}')
        data, query = self.rfile.read(size), parse_qs(url.query)
        try:
            ends = [tuple(map(float, query[k][0].split(","))) if k in query else None for k in ("start", "goal")]
            replay = solve(data, *ends)
        except MazeError as e:
            return self.reply(422, json.dumps({"error": str(e)}))
        last_replay["replay"] = replay
        self.reply(200, json.dumps(replay))

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    address = f"http://127.0.0.1:{a.port}"
    print(f"Maze escape is running at {address}  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

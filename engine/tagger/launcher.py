"""Deep Scout Tagger for Windows: a tiny offline app.

Serves the Tagger page from this computer only (127.0.0.1) and opens it in its own Edge app window
(or the default browser). Nothing goes on the internet. Closing the window stops it.
Tags save by themselves to Documents\\Deep Scout Tagger\\tags\\<match>.json (the previous copy kept as .bak).
The same app in C, buildable from any computer, is tagger_app.c (see make_page_h.py).
"""
import http.server
import re
import urllib.parse
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

PORT = 47615  # fixed, so the app's saved tags stay with it between runs
HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
PAGE = (HERE / "Deep Scout Tagger.html").read_bytes()
TAGS = Path.home() / "Documents" / "Deep Scout Tagger" / "tags"
last_seen = [time.time()]


def tag_file(path):
    k = urllib.parse.parse_qs(urllib.parse.urlparse(path).query).get("k", [""])[0]
    k = re.sub(r"[^A-Za-z0-9.-]", "_", k)[:120]
    return TAGS / f"{k}.json" if k else None
closing = [0.0]


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        last_seen[0], closing[0] = time.time(), 0.0
        if self.path.startswith("/load"):
            f = tag_file(self.path)
            if not f or not f.exists():
                self.send_response(404)
                self.end_headers()
                return
            body = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(PAGE)

    def do_POST(self):  # tags to the file on this PC; the page says goodbye when its window closes
        if self.path.startswith("/save"):
            closing[0] = 0.0
            f = tag_file(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if 0 < n < 64 << 20 else b""
            if not f or not body:
                self.send_response(413)
                self.end_headers()
                return
            TAGS.mkdir(parents=True, exist_ok=True)
            if f.exists():
                shutil.copyfile(f, f.with_suffix(".json.bak"))
            tmp = f.with_suffix(".json.tmp")
            tmp.write_bytes(body)
            os.replace(tmp, f)
            msg = str(TAGS).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return
        if self.path == "/bye":
            closing[0] = time.time()
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


def main():
    url = f"http://127.0.0.1:{PORT}/"
    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:  # already running: just open another window
        srv = None
    edge = shutil.which("msedge") or next((p for p in (
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe")) if os.path.exists(p)), None)
    if edge:
        subprocess.Popen([edge, f"--app={url}", "--window-size=1400,900"])
    else:
        webbrowser.open(url)
    if not srv:
        return
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    while True:  # stop a few seconds after the window closed (a reload asks for the page again in time)
        time.sleep(1)
        if closing[0] and time.time() - closing[0] > 4:
            break
    srv.shutdown()


if __name__ == "__main__":
    main()

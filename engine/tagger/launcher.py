"""Deep Scout Tagger for Windows: a tiny offline app.

Serves the Tagger page from this computer only (127.0.0.1) and opens it in its own Edge app window
(or the default browser). Nothing goes on the internet. Closing the window stops it.
Built into "Deep Scout Tagger.exe" by .github/workflows/tagger-exe.yml.
"""
import http.server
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
last_seen = [time.time()]
closing = [0.0]


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        last_seen[0], closing[0] = time.time(), 0.0
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(PAGE)

    def do_POST(self):  # the page says goodbye when its window closes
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

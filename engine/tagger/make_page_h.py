"""Embed the Tagger page in the Windows app: writes page.h next to tagger_app.c.

Build "Deep Scout Tagger.exe" on any computer with zig (pip install ziglang):
    python make_page_h.py
    python -m ziglang cc -target x86_64-windows-gnu -O2 -s -Wl,--subsystem,windows -o "Deep Scout Tagger.exe" tagger_app.c -lws2_32 -lshell32
"""
from pathlib import Path

here = Path(__file__).resolve().parent
d = (here / "Deep Scout Tagger.html").read_bytes()
with open(here / "page.h", "w") as f:
    f.write("static const unsigned char PAGE[] = {\n")
    for i in range(0, len(d), 24):
        f.write(",".join(str(b) for b in d[i:i + 24]) + ",\n")
    f.write("};\n")
print(f"page.h: {len(d)} bytes")

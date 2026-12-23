"""A small copy of the results for tagging on a phone: photos, small clips and the event list, no match video.

    python -m dsv.phone_pack RESULTS_FOLDER results_phone.zip

It is the same match to the tagger (same id), so tags made on the phone show up on the computer and back.
"""
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def build(res, target, width=720, crf=29, log=print):
    res, target = Path(res), Path(target)
    rp = res / "review_pack"
    man = json.loads((rp / "manifest.json").read_text())
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((rp / "clips").glob("*.mp4")):
            small = Path(tmp) / f.name
            r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(f), "-vf", f"scale='min({width},iw)':-2", "-an", "-c:v", "libx264",
                                "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(small)])
            z.write(small if r.returncode == 0 else f, f"review_pack/clips/{f.name}", compress_type=zipfile.ZIP_STORED)
            small.unlink(missing_ok=True)
        for f in sorted((rp / "crops").glob("*.jpg")):
            z.write(f, f"review_pack/crops/{f.name}", compress_type=zipfile.ZIP_STORED)
        man["phone"] = True
        z.writestr("review_pack/manifest.json", json.dumps(man))
        for n in ("halves.json", "status.json", "goals.csv"):
            if (res / n).exists():
                z.write(res / n, n)
    log(f"phone pack: {target.name}, {target.stat().st_size / 1e6:.0f} MB")
    return target


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])

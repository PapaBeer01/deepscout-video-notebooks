"""Makes a video the engine can work with, once, before anything else.

Two things went wrong with downloaded matches: some are AV1 or HEVC, which OpenCV often cannot decode (every frame is
missing, and the run would end with nothing), and some are 720p, while the ball and line settings were tuned at 1080p.
Such a video is turned into a 1080p H.264 copy next to the original. A 1080p video that OpenCV can read is left alone.
"""
import subprocess
import time
from pathlib import Path

import cv2


def readable(video):
    """Can OpenCV really decode it, at the start and in the middle?"""
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok = n > 0
    for f in (0, n // 2):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        got, im = cap.read()
        ok = ok and got and im is not None
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return ok, h


def ready(video, height=1080, log=print):
    video = Path(video)
    ok, h = readable(video)
    if ok and h >= 0.9 * height:
        return video
    out = video.with_name(video.stem + "_ready.mp4")
    if out.exists() and readable(out)[0]:
        log(f"using the converted copy {out.name}")
        return out
    from .stage2 import _codec
    enc = _codec(18)
    if "libx264" in enc:  # a working copy, thrown away afterwards
        enc = ["-c:v", "libx264", "-preset", "superfast", "-crf", "21"]  # about 5 GB a match
    tmp = out.with_name(out.stem + "_part.mp4")
    log(f"converting the video ({'OpenCV cannot read this format' if not ok else f'{h} lines high'}) to 1080p H.264: this happens once")
    t0 = time.time()
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-an", "-sn", "-vf", f"scale=-2:'max({height},ih)':flags=lanczos", *enc,
                        "-g", "50", "-pix_fmt", "yuv420p", str(tmp)], capture_output=True, text=True)
    good, _ = readable(tmp) if tmp.exists() else (False, 0)
    if r.returncode or not good:
        raise SystemExit("the video could not be converted:\n" + r.stderr[-1500:])
    tmp.rename(out)
    log(f"converted in {(time.time() - t0) / 60:.1f} min")
    return out

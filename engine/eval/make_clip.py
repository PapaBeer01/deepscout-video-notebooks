"""Cut a hand-checking clip out of a match video, frame-exact, and print its clips.csv row.

    python -m eval.make_clip MATCH.mp4 --start 600 --seconds 120 --clip-id tac1 --match-id my_match --camera tactical

Writes eval_data/<clip-id>/<clip-id>.mp4 to upload to CVAT. The clip's first frame is video frame
round(start x fps), which goes into clips.csv as start_frame, so the scorer can line the clip up with the run.
It also warns when the video's frame rate varies (common on YouTube downloads): the pipeline turns frame numbers
into seconds with one fixed rate, so a varying rate makes times drift.
"""
import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path


def probe(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=r_frame_rate,avg_frame_rate,width,height,nb_frames", "-of", "json", str(video)],
                       capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    return float(Fraction(s["r_frame_rate"])), float(Fraction(s["avg_frame_rate"] or s["r_frame_rate"])), s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float, required=True, help="seconds into the video")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--clip-id", required=True)
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--camera", choices=["tactical", "broadcast"], required=True)
    ap.add_argument("--out", default="eval_data")
    a = ap.parse_args(argv)
    fps, avg, s = probe(a.video)
    if abs(fps - avg) > 0.01 * fps:
        print(f"warning: frame rate varies ({fps:.3f} nominal, {avg:.3f} average). Convert the match to a fixed rate first, e.g.\n"
              f"  ffmpeg -i {a.video} -vf fps={round(fps)} -c:v libx264 -crf 18 -c:a copy fixed.mp4\n"
              "and run both the analysis and this cut on the fixed file.")
    f0 = round(a.start * fps)
    n = round(a.seconds * fps)
    out = Path(a.out) / a.clip_id
    out.mkdir(parents=True, exist_ok=True)
    mp4 = out / f"{a.clip_id}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(a.video), "-vf",
                    f"trim=start_frame={f0}:end_frame={f0 + n},setpts=PTS-STARTPTS", "-an", "-c:v", "libx264",
                    "-crf", "16", "-pix_fmt", "yuv420p", str(mp4)], check=True)
    print(f"clip -> {mp4}  ({s['width']}x{s['height']}, {fps:.3f} fps, video frames {f0}-{f0 + n - 1})")
    print("clips.csv row:")
    print("clip_id,match_id,camera,gt_dir,start_frame,frame_base,split")
    print(f"{a.clip_id},{a.match_id},{a.camera},{a.clip_id},{f0},1,test")


if __name__ == "__main__":
    main()

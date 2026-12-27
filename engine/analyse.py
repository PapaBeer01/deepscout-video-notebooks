"""Deep Scout Video, stage 1.

Usage:
  python analyse.py match.mp4 --mode broadcast --pitch-model PITCH_MODEL_ID     (stage 1 + 2)
  python analyse.py match.mp4 --mode broadcast
  python analyse.py match.mp4 --mode tactical --start 60 --end 180

Writes a folder next to the video (or --out) with tracks.csv, ball.csv, frames.csv, tracklets.csv
and check_video.mp4. If a run is stopped, run the same command again and it resumes.
"""
import argparse
import shutil
from pathlib import Path

try:  # no usage reporting from the YOLO library
    from ultralytics import settings as _ul
    _ul.update({"sync": False})
except Exception:
    pass

from dsv.config import for_mode
from dsv.pipeline import pass1, pass2, pass3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--mode", choices=["broadcast", "tactical"], default="broadcast")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--end", type=float, default=None, help="end time in seconds")
    ap.add_argument("--out", default=None, help="output folder")
    ap.add_argument("--no-openvino", action="store_true", help="use plain PyTorch instead of OpenVINO")
    ap.add_argument("--no-video", action="store_true", help="skip the check video")
    ap.add_argument("--fresh", action="store_true", help="ignore any saved progress and start again")
    ap.add_argument("--detector", choices=["yolo", "custom", "roboflow-local", "roboflow-cloud"], default="yolo",
                    help="yolo = free built-in model; custom = your trained models/players_best.pt; roboflow-* = your Roboflow model (needs ROBOFLOW_API_KEY)")
    ap.add_argument("--rf-model", default=None, help="Roboflow model id, default soccer-players-xy9vk/2")
    ap.add_argument("--pitch-model", default=None,
                    help="Stage 2: Roboflow pitch keypoint model id (runs on your PC); adds metres, possession, radar")
    ap.add_argument("--pitch-yolo", default=None, help="Stage 2 with our own pitch model (weights .pt), runs locally")
    ap.add_argument("--lineup", default=None, help="lineup.json saved from the Tagger's Lineups tab: names and numbers go into results.zip")
    ap.add_argument("--model", default=None, help="player detector weights for --detector custom (default models/players_best.pt)")
    ap.add_argument("--imgsz-det", type=int, default=None, help="detector input size (e.g. 1280 for the 1280 model)")
    ap.add_argument("--no-openvino-export", action="store_true")
    ap.add_argument("--pitch-points", default=None, help="Stage 2 without the model: JSON of hand-marked pitch points")
    ap.add_argument("--pitch-track", default=None,
                    help="Stage 2 by following the camera and snapping to the pitch lines, from seed points (JSON)")
    ap.add_argument("--pitch-every", type=float, default=2.0, help="seconds between pitch model runs")
    ap.add_argument("--ball-model", default=None, help="dedicated ball detector weights (.pt): stronger ball finding")
    ap.add_argument("--ball-tile", type=int, default=0, help="run the ball model on tiles of this size at full resolution (640); 0 = whole frame, shrunk")
    ap.add_argument("--ball-every", type=int, default=1, help="run the ball model on every n-th analysed frame (2 halves its cost)")
    ap.add_argument("--kits", default=None, help="the two shirt colours, e.g. \"#75aadb,#00843d\" (team A, team B): stops a third colour becoming a team")
    ap.add_argument("--events", choices=["touch", "nearest"], default="touch", help="touch = who touched the ball; nearest = the older rules")
    ap.add_argument("--fast", action="store_true", help="read the video once, in several processes, on every graphics card (fast.py)")
    ap.add_argument("--workers", type=int, default=None, help="--fast: how many processes (default: one per processor core, up to 6)")
    ap.add_argument("--ball-scan", type=int, default=3, help="--fast: whole-picture ball search every n-th time; in between only near the last balls. 1 = always whole")
    ap.add_argument("--det-fps", type=float, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--tiles", type=int, default=None)
    a = ap.parse_args()
    cfg = for_mode(a.mode, det_fps=a.det_fps, imgsz=a.imgsz, tiles=a.tiles)
    cfg.model = str(Path(__file__).with_name("yolo11n.pt"))
    cfg.openvino = not a.no_openvino
    cfg.detector = a.detector
    if a.detector == "custom":
        cfg.model = a.model or str(Path(__file__).with_name("models") / "players_best.pt")
    if a.imgsz_det:
        cfg.imgsz = a.imgsz_det
    if a.rf_model:
        cfg.rf_model = a.rf_model
    video = Path(a.video)
    out = Path(a.out) if a.out else video.with_name(video.stem + "_deepscout")
    if a.fresh and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    from dsv import prepare
    import time as _time
    _t = _time.time()
    video = prepare.ready(video)
    prep_s = round(_time.time() - _t, 1)
    print(f"{video.name}: mode={cfg.mode} det_fps={cfg.det_fps} ball_fps={cfg.ball_fps} imgsz={cfg.imgsz} tiles={cfg.tiles}")
    if a.ball_model and not a.fast:
        from dsv import ball_model
        ball_model.install(a.ball_model, tile=a.ball_tile, every=a.ball_every)
    cfg.extra["kits"] = a.kits
    cfg.extra["ball_every"] = a.ball_every if a.ball_model else 1
    import os
    import time
    workers = a.workers or min(6, max(1, os.cpu_count() or 1))
    clock, t0 = ([("Convert the video", prep_s)] if prep_s > 5 else []), time.time()

    def lap(name):  # how long each part took: printed at the end and kept in timing.json
        nonlocal t0
        clock.append((name, round(time.time() - t0, 1)))
        t0 = time.time()
    if a.fast:
        import json
        from dsv import fast
        cfg.extra["workers"] = workers
        seeds = [int(round(it["time_s"] * fast.video_fps(video))) for it in json.load(open(a.pitch_track))] if a.pitch_track else []
        S = fast.pass1(video, out, cfg, a.start, a.end, workers=a.workers, ball_model=a.ball_model, tile=a.ball_tile, every=a.ball_every,
                       scan=a.ball_scan, line_every_s=a.pitch_every, line_seeds=seeds)
    else:
        S = pass1(video, out, cfg, a.start, a.end)
    lap("Watch the match")
    teams, colours, path = pass2(S, out, cfg)
    lap("Teams and ball path")
    if a.pitch_model or a.pitch_points or a.pitch_yolo or a.pitch_track:
        from dsv import stage2
        if a.pitch_track:  # follow the camera and snap to the pitch lines, from seed points
            from dsv import pitch_track
            stage2.homographies = pitch_track.homographies
        cfg.extra.update(pitch_model=a.pitch_model, pitch_points=a.pitch_points, pitch_yolo=a.pitch_yolo, pitch_track=a.pitch_track,
                         pitch_every_s=a.pitch_every)
        R = stage2.run(video, S, teams, colours, path, out, cfg)
        lap("Pitch map and possession")
        from dsv import creative, events, health, identity, physical, review_pack, stage3, verify
        hl = health.Health(out)  # every step is written down in status.json: a failure is shown, never hidden
        hl.step("Distance and speed", lambda: physical.run(out))
        hl.step("Tracking checks", hl.tracking)
        if a.mode == "tactical" and not a.pitch_track:  # it maps every frame and says so, but to the wrong place
            hl.check("Pitch points", "none", False, False, "the pitch was mapped by the pitch model alone, which is wrong on tactical cameras",
                     "run again with MATCH or PITCH_SEEDS set: positions, distances and events can't be used")
        if (S["range"][1] - S["range"][0]) / S["fps"] > 30 * 60:  # full matches: halves, tilt, report
            hl.step("Halves, goals, report", lambda: stage3.run(out))
        if (S["range"][1] - S["range"][0]) / S["fps"] > 30 * 60 or (out / "halves.json").exists():
            H = ["halves.json"]
            hl.step("Who is who", lambda: identity.build(out), H)
            hl.step("Events", lambda: events.detect(out, mode=a.events), H)
            hl.step("Verify events", lambda: verify.run(out), H + ["events.csv"])
            hl.step("xG, xT and creative stats", lambda: creative.run(out), H + ["events.csv"])
            hl.step("Event checks", hl.events, H + ["events.csv"])
            hl.finish()
            lap("Match analysis")
            hl.step("Review pack", lambda: review_pack.build(out, video, lineup=a.lineup, video_start=S["range"][0] / S["fps"], workers=workers), H)
            lap("Photos and clips")
        hl.finish()
        if not a.no_video:
            if a.fast and workers > 1:
                stage2.render_parallel(video, S, R, colours, path, out, workers)
            else:
                stage2.render(video, S, R, colours, path, out)
            lap("Check video")
    elif not a.no_video:
        pass3(video, S, teams, colours, path, out)
    import json
    (out / "timing.json").write_text(json.dumps(dict(steps=clock, minutes=round(sum(s for _, s in clock) / 60, 1), fast=a.fast, workers=workers)))
    print("TIME  " + "  |  ".join(f"{n} {s / 60:.1f} min" for n, s in clock) + f"  |  total {sum(s for _, s in clock) / 60:.1f} min")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()

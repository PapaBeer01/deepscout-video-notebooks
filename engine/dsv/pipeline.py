"""Stage 1 pipeline: detect -> track -> teams -> ball path -> files (+ annotated video).

Pass 1 streams the video once (resumable from a checkpoint). Pass 2 works on the saved data only.
Pass 3 re-reads the video to draw the check video.
"""
import csv
import pickle
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import ball as ballmod
from .detect import make_detector
from .field import FieldInfo, colour_hist, is_cut
from .teams import assign_teams, pitch_ref, shirt_feature, split_switches
from .tracker import CameraMotion, Tracker


def _steps(fps, cfg):
    bstep = max(1, round(fps / cfg.ball_fps))
    dstep = bstep * max(1, round((fps / bstep) / cfg.det_fps))
    return bstep, dstep


def _new_tracker(fps_eff, cfg, next_id):
    t = Tracker(max_miss=int(cfg.track_buffer_s * fps_eff))
    t.next_id = next_id
    return t


CROP_CLASSES = {"gametime": 5.0, "score": 5.0, "team_name": 60.0, "playername": 1.0}  # seconds between saved crops


def _keep_extras(S, det, frame, fi, t, out):
    """Logs scoreboard/goalpost/name-caption boxes and saves small crops for reading later (Stage 3)."""
    ex = getattr(det, "last_extras", [])
    if not ex:
        return
    rows = S.setdefault("extras", [])
    last = S.setdefault("extra_last", {})
    d = out / "extras"
    h, w = frame.shape[:2]
    for name, x1, y1, x2, y2, conf in ex:
        rows.append((fi, round(t, 2), name, round(x1), round(y1), round(x2), round(y2), round(conf, 3)))
        gap = CROP_CLASSES.get(name)
        if gap is None or t - last.get(name, -1e9) < gap:
            continue
        last[name] = t
        a, b = max(0, int(y1) - 4), min(h, int(y2) + 4)
        c, e = max(0, int(x1) - 4), min(w, int(x2) + 4)
        if b - a > 4 and e - c > 4:
            d.mkdir(exist_ok=True)
            cv2.imwrite(str(d / f"{name}_{fi:07d}.jpg"), frame[a:b, c:e], [cv2.IMWRITE_JPEG_QUALITY, 92])


def pass1(video, out, cfg, start=0.0, end=None, log=print):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(start * fps)
    f1 = min(nframes, int(end * fps)) if end else nframes
    bstep, dstep = _steps(fps, cfg)
    ck = out / "checkpoint.pkl"
    if ck.exists():
        S = pickle.loads(ck.read_bytes())
        log(f"resuming from {S['next'] / fps:.1f}s")
    else:
        S = dict(next=f0 - (f0 % bstep), rows=[], feats=defaultdict(list), ballframes=[], meta=[], seg=0,
                 roles={}, tracker=None, cam=CameraMotion(), camlog=[], acc=np.eye(3), nextid=1, prev_hist=None, last_boxes=np.zeros((0, 4)), wide_prev=False)
    det = make_detector(cfg)
    cap.set(cv2.CAP_PROP_POS_FRAMES, S["next"])
    fi, t_wall, last_ck = S["next"], time.time(), S["next"]
    while fi < f1:
        ok = cap.grab()
        if not ok:
            break
        if fi % bstep:
            fi += 1
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        t = fi / fps
        is_det = fi % dstep == 0
        hist = colour_hist(frame)
        cut = is_cut(S["prev_hist"], hist, cfg)
        S["prev_hist"] = hist
        field = FieldInfo(frame, cfg)
        wide = field.field_frac >= cfg.min_field_frac if cfg.mode == "broadcast" else True
        pb = pc = yb = yc = None
        if wide and is_det:
            pb, pc, yb, yc = det(frame)
            _keep_extras(S, det, frame, fi, t, out)
            keep = []
            for i, b in enumerate(pb):  # feet must stand on grass (drops crowd, benches, boards)
                bw, bh = b[2] - b[0], b[3] - b[1]
                if field.on_field((b[0] + b[2]) / 2, b[3], margin=6) and \
                        field.grass_frac(b[0] - 0.3 * bw, b[3] - 0.05 * bh, b[2] + 0.3 * bw, b[3] + 0.2 * bh) > 0.35:
                    keep.append(i)
            roles = [det.last_roles[i] for i in keep]
            pb, pc = pb[keep], pc[keep]
            if cfg.mode == "broadcast" and len(pb) >= 3:
                if np.median(pb[:, 3] - pb[:, 1]) / frame.shape[0] > cfg.max_player_h:
                    wide = False  # close-up of players
        if not wide or cut or (wide and not S["wide_prev"]):
            if cut or not wide or S["tracker"] is None:
                S["seg"] += 1
                if S["tracker"] is not None:
                    S["nextid"] = S["tracker"].next_id
                S["tracker"] = None
                S["cam"].reset()
                S["acc"] = np.eye(3)
        S["wide_prev"] = wide
        S["meta"].append((fi, round(t, 3), "wide" if wide else "skip", S["seg"], int(cut)))
        if wide:
            M, cam_ok = S["cam"](frame, S["last_boxes"])
            M3 = np.vstack([M, [0, 0, 1]])
            S["acc"] = M3 @ S["acc"]
            S["camlog"].append((fi, S["seg"], int(cam_ok), *[round(float(v), 5) for v in M.flatten()]))
            if is_det:
                if S["tracker"] is None:
                    S["tracker"] = _new_tracker(fps / dstep, cfg, S["nextid"])
                _ref = pitch_ref(frame, cfg)
                feats = [shirt_feature(frame, b, cfg, _ref) for b in pb]
                tr = S["tracker"].update(S["acc"][:2], pb, pc, feats)
                S["acc"] = np.eye(3)
                boxes = []
                for tid, b, c, j in tr:
                    S["rows"].append((fi, round(t, 3), S["seg"], tid, *[round(float(v), 1) for v in b], round(float(c), 3), roles[j]))
                    rc = S["roles"].setdefault(tid, {})
                    rc[roles[j]] = rc.get(roles[j], 0) + 1
                    f = feats[j]
                    if f is not None and len(S["feats"][tid]) < 25:
                        S["feats"][tid].append(f)
                    if f is not None:  # shirt colour along the whole track, to catch identity switches
                        cnt = S.setdefault("featn", {})
                        cnt[tid] = cnt.get(tid, 0) + 1
                        ff = S.setdefault("featf", {}).setdefault(tid, [])
                        if cnt[tid] % 3 == 1 and len(ff) < 600:
                            ff.append((fi, f))
                    boxes.append(b)
                S["last_boxes"] = np.array(boxes).reshape(-1, 4) if boxes else pb
            cands = ballmod.candidates(frame, field, cfg, S["last_boxes"], yb, yc)
            S["ballframes"].append(dict(f=fi, t=t, seg=S["seg"], cands=cands, M=M3))
        fi += 1
        if fi - last_ck >= 60 * fps:  # checkpoint about every minute of video
            S["next"] = fi + (-fi % bstep)
            ck.write_bytes(pickle.dumps(S))
            last_ck = fi
            done = (fi - f0) / max(1, f1 - f0)
            el = time.time() - t_wall
            log(f"  {t:7.1f}s of video  {done * 100:5.1f}%  ({(fi - f0) / fps / max(el, 1e-6):.2f}x real time)")
    cap.release()
    S["next"] = f1
    S["fps"], S["bstep"], S["dstep"], S["range"] = fps, bstep, dstep, (f0, f1)
    ck.write_bytes(pickle.dumps(S))
    log(f"pass 1 done in {time.time() - t_wall:.0f}s")
    return S


def pass2(S, out, cfg, log=print):
    tlen = defaultdict(int)
    for r in S["rows"]:
        tlen[r[3]] += 1
    nsplit = split_switches(S)
    if nsplit:
        log(f"teams: {nsplit} tracks split where the shirt colour changed (the tracker jumped to another player)")
        tlen = defaultdict(int)
        for r in S["rows"]:
            tlen[r[3]] += 1
    # the shirt colour sampled along the WHOLE track decides the team, not only its first 5 seconds
    whole = {t: [f for _, f in ff] for t, ff in S.get("featf", {}).items() if len(ff) >= 4}
    S["feats"].update({t: fs for t, fs in whole.items() if len(fs) * 3 > len(S["feats"].get(t, []))})
    teams, colours = assign_teams(S["feats"], tlen, kits=cfg.extra.get("kits"))
    role = {t: max(r.items(), key=lambda kv: kv[1])[0] for t, r in S.get("roles", {}).items()}
    for t, r in role.items():
        if r == "referee":  # the model says referee: never count him for a team
            teams[t] = "other"
    nshirt = ballmod.mark_shirts(S["ballframes"], S["rows"])
    log(f"ball: {nshirt} candidates were on a player's chest or back (shirt numbers), trusted less")
    nstatic = ballmod.mark_static(S["ballframes"], window=int(1.5 * cfg.ball_fps))
    log(f"ball: {nstatic} candidates marked as fixed pitch marks")
    path = ballmod.count_skipped_as_seen(ballmod.solve_path(S["ballframes"], cfg), cfg.extra.get("ball_every", 1))
    seen = sum(1 for p in path if p and p[2] == "seen")
    filled = sum(1 for p in path if p and p[2] == "filled")
    log(f"teams: {sum(v == 'A' for v in teams.values())} A tracks, {sum(v == 'B' for v in teams.values())} B, "
        f"{sum(v == 'other' for v in teams.values())} other | ball: seen {seen}, bridged {filled}, of {len(path)} frames")
    with open(out / "extras.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "t", "cls", "x1", "y1", "x2", "y2", "conf"])
        wr.writerows(S.get("extras", []))
    with open(out / "tracks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "segment", "track_id", "x1", "y1", "x2", "y2", "conf", "role", "team"])
        for r in S["rows"]:
            w.writerow([*r, teams.get(r[3], "other")])
    with open(out / "ball.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "segment", "x", "y", "kind"])
        for bf, p in zip(S["ballframes"], path):
            w.writerow([bf["f"], round(bf["t"], 3), bf["seg"], *(("%.1f" % p[0], "%.1f" % p[1], p[2]) if p else ("", "", "none"))])
    with open(out / "camera.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "segment", "ok", "a11", "a12", "tx", "a21", "a22", "ty"])
        w.writerows(S["camlog"])
    with open(out / "frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "shot", "segment", "cut"])
        w.writerows(S["meta"])
    first, last = {}, {}
    for r in S["rows"]:
        first.setdefault(r[3], r[1])
        last[r[3]] = r[1]
    with open(out / "tracklets.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["track_id", "team", "role", "detections", "first_s", "last_s", "shirt_number", "player_name"])
        for tid in sorted(tlen):
            w.writerow([tid, teams.get(tid, "other"), role.get(tid, "player"), tlen[tid], first[tid], last[tid], "", ""])
    return teams, colours, path


def _ellipse(img, box, col, label):
    x1, y1, x2, y2 = box
    cx, w = int((x1 + x2) / 2), max(6, int(x2 - x1))
    cv2.ellipse(img, (cx, int(y2)), (w // 2 + 2, max(3, int(0.35 * w / 2) + 2)), 0, -45, 235, col, 2, cv2.LINE_AA)
    cv2.putText(img, label, (cx - 8, int(y2) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, label, (cx - 8, int(y2) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)


def pass3(video, S, teams, colours, path, out, log=print, max_w=1280):
    """Draw the check video at the ball-frame rate; players are interpolated between detection frames."""
    fps, bstep = S["fps"], S["bstep"]
    by_tid = defaultdict(list)
    for r in S["rows"]:
        by_tid[r[3]].append((r[0], np.array(r[4:8])))
    interp = defaultdict(dict)  # frame -> {tid: box}
    for tid, lst in by_tid.items():
        for (fa, ba), (fb, bb) in zip(lst, lst[1:]):
            for f in range(fa, fb, bstep):
                a = (f - fa) / (fb - fa)
                interp[f][tid] = ba + a * (bb - ba)
        interp[lst[-1][0]][tid] = lst[-1][1]
    ballat = {bf["f"]: p for bf, p in zip(S["ballframes"], path)}
    shot = {m[0]: m[2] for m in S["meta"]}
    cap = cv2.VideoCapture(str(video))
    f0, f1 = S["range"]
    f0 -= f0 % bstep
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sc = min(1.0, max_w / W)
    vw = cv2.VideoWriter(str(out / "check_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / bstep, (int(W * sc), int(H * sc)))
    fi = f0
    while fi < f1:
        if not cap.grab():
            break
        if fi % bstep:
            fi += 1
            continue
        _, img = cap.retrieve()
        for tid, box in interp.get(fi, {}).items():
            tm = teams.get(tid, "other")
            _ellipse(img, box, colours.get(tm, (255, 255, 255)), str(tid))
        p = ballat.get(fi)
        if p:
            x, y = int(p[0]), int(p[1])
            col = (0, 255, 0) if p[2] == "seen" else (0, 180, 255)
            cv2.drawMarker(img, (x, y - 14), col, cv2.MARKER_TRIANGLE_DOWN, 14, 2, cv2.LINE_AA)
        if shot.get(fi) == "skip":
            cv2.putText(img, "skipped: not the wide view", (20, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(img, f"{fi / fps:6.1f}s", (W - 150, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if sc < 1:
            img = cv2.resize(img, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
        vw.write(img)
        fi += 1
    vw.release()
    log("check video written")

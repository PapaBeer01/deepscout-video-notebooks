"""Stage 2: pitch positions in metres, clean-up of who is who, speed/distance, possession, radar video.

Runs after Stage 1 (it uses the Stage 1 checkpoint and its team / ball results).
"""
import bisect
import csv
import pickle
from collections import defaultdict

import cv2
import numpy as np

from . import pitch
from .pitch_draw import radar, radar_base
from .pitch_template import L, W, BOX_L

MAX_SPEED = 10.0          # m/s (36 km/h); faster than any player = tracking noise
POSS_DIST = 1.6           # m; ball this close to a player's feet = he can play it
POSS_CONFIRM = 2          # analysed frames in a row before possession changes hands
POSS_RELEASE_S = 1.0      # no one near the ball this long = ball loose / in flight
POSS_TEAM_S = 0.8         # the other team must keep the ball this long before team possession switches


def _boxes_lookup(S):
    bx = defaultdict(list)
    for r in S["rows"]:
        bx[r[0]].append(r[4:8])
    keys = sorted(bx)

    def at(f):
        i = bisect.bisect_right(keys, f) - 1
        return bx[keys[i]] if i >= 0 else []
    return at


def homographies(video, S, out, cfg, log=print):
    frames = [bf["f"] for bf in S["ballframes"]]
    segs = {bf["f"]: bf["seg"] for bf in S["ballframes"]}
    ck = out / "camera_h.pkl"
    if ck.exists():
        camH = pickle.loads(ck.read_bytes())
    else:
        camH = pitch.camera_homographies(video, frames, segs, _boxes_lookup(S), log=log)
        ck.write_bytes(pickle.dumps(camH))
    if cfg.extra.get("pitch_points"):
        anchors = pitch.ManualPoints(cfg.extra["pitch_points"]).anchors(video, S["fps"])
    elif cfg.extra.get("pitch_yolo"):
        ak = out / "pitch_anchors.pkl"
        if ak.exists():
            anchors = pickle.loads(ak.read_bytes())
        else:
            src = pitch.YoloPitch(cfg.extra["pitch_yolo"], every_s=cfg.extra.get("pitch_every_s", 2.0))
            anchors = src.anchors(video, S["fps"], frames, log=log)
            ak.write_bytes(pickle.dumps(anchors))
    elif cfg.extra.get("pitch_model"):
        ak = out / "pitch_anchors.pkl"
        if ak.exists():
            anchors = pickle.loads(ak.read_bytes())
        else:
            src = pitch.RoboflowPitch(cfg.extra["pitch_model"], every_s=cfg.extra.get("pitch_every_s", 2.0), log=log)
            anchors = src.anchors(video, S["fps"], frames, log=log)
            ak.write_bytes(pickle.dumps(anchors))
    else:
        raise SystemExit("Stage 2 needs --pitch-yolo weights.pt, --pitch-model MODEL_ID or --pitch-points file.json")
    return pitch.build(frames, segs, camH, anchors, log=log)


def ball_on_pitch(S, Hs, path, cfg, log=print, edge=1.5):
    """Spare balls lie beyond the touchline and behind the goals, and the ball model is as sure of them as of the
    match ball. Stage 1 chose the ball before it knew where the lines are; now it is known, so drop every candidate
    more than `edge` m outside the pitch and find the best path again. Frames with no mapping keep all candidates."""
    from . import ball as ballmod
    fr, gone, n = [], 0, 0
    # a ball that lies still just over a line, for seconds, is a spare one (a throw-in or corner is taken from the line)
    far, spare = [], set()
    for bf in S["ballframes"]:
        h = Hs.get(bf["f"])
        if h is not None and bf["cands"]:
            for q, (x, y) in enumerate(pitch.to_pitch(h[0], [q[:2] for q in bf["cands"]])):
                if -edge < x < L + edge and -edge < y < W + edge and (x < -0.4 or x > L + 0.4 or y < -0.4 or y > W + 0.4):
                    far.append((bf["f"], q, x / 0.8, y / 0.8, bf["t"] / 5.0))
    if far:
        from scipy.spatial import cKDTree
        a = np.array([v[2:] for v in far])
        for v, near in zip(far, cKDTree(a).query_ball_point(a, 1.0)):
            if len({far[i][0] for i in near}) >= 25:
                spare.add(v[:2])
    for bf in S["ballframes"]:
        h = Hs.get(bf["f"])
        c = bf["cands"]
        if h is not None and c:
            xy = pitch.to_pitch(h[0], [q[:2] for q in c])
            ok = (xy[:, 0] > -edge) & (xy[:, 0] < L + edge) & (xy[:, 1] > -edge) & (xy[:, 1] < W + edge)
            ok &= np.array([(bf["f"], q) not in spare for q in range(len(c))])
            n += len(c)
            gone += int((~ok).sum())
            c = [q for q, k in zip(c, ok) if k]
        fr.append(dict(bf, cands=c))
    if not gone:
        return path
    new = ballmod.count_skipped_as_seen(ballmod.solve_path(fr, cfg), cfg.extra.get("ball_every", 1))
    moved = sum(1 for p, q in zip(path, new) if p and (not q or np.hypot(p[0] - q[0], p[1] - q[1]) > 20))
    log(f"ball: {gone} of {n} candidates were outside the pitch (spare balls, staff); the ball's path changed in {moved} of {len(path)} frames")
    return new


TOP_SPEED = 45.0   # m/s: no ball moves faster over the pitch (hardest shots are about 40)
EASY_SPEED = 20.0  # m/s: a pass moves slower than this; every metre a jump covers beyond it ...
JUMP_COST = 0.6    # ... costs this many sightings, so a short trip to a shirt number and back is not worth keeping


def one_ball(ballm, times, log=print, back_s=3.0, fill=6):
    """There is one ball, and it cannot be in two far-apart places a moment later. Stage 1 looks for it in the picture,
    where it may let go of the ball and pick up a line crossing or a shirt number for a second; every trip there and
    back became two passes. Here, in metres: keep the longest run of sightings one real ball could have travelled and
    forget the rest. Holes of up to `fill` ball frames are bridged. Returns the cleaned {frame: (x, y, kind)}."""
    fr = np.array(sorted(ballm))
    seen = np.array([f for f in fr if ballm[f][2] == "seen"])
    n = len(seen)
    if n < 3:
        return ballm
    T, X = np.array([times[f] for f in seen]), np.array([ballm[f][:2] for f in seen], float)
    best, back = np.ones(n), np.full(n, -1)
    lo, old, old_i = 0, 0.0, -1       # old: the best run that ended more than back_s ago (the whole pitch is in reach by now)
    for j in range(1, n):
        while T[j] - T[lo] > back_s:
            if best[lo] > old:
                old, old_i = best[lo], lo
            lo += 1
        w, k = old, old_i
        if lo < j:
            d = np.hypot(X[lo:j, 0] - X[j, 0], X[lo:j, 1] - X[j, 1])
            dt = T[j] - T[lo:j]
            ok = np.where(d <= TOP_SPEED * dt + 3.0,  # 3 m: mapping error, a ball in the air
                          best[lo:j] - JUMP_COST * np.maximum(0.0, d - EASY_SPEED * dt - 0.5), -1.0)
            i = len(ok) - 1 - int(np.argmax(ok[::-1]))
            if ok[i] >= w and ok[i] > 0:
                w, k = ok[i], lo + i
        best[j], back[j] = 1 + w, k
    j, keep = int(np.argmax(best)), []
    while j >= 0:
        keep.append(j)
        j = back[j]
    keep = keep[::-1]
    if len(keep) == n:
        return ballm
    out = {}
    pos = np.searchsorted(fr, seen)   # where each sighting stands among the ball frames
    for q, i in enumerate(keep):
        out[int(seen[i])] = ballm[seen[i]]
        if q + 1 == len(keep):
            break
        k = keep[q + 1]
        if k == i + 1:                # nothing taken out here: the bridge stage 1 made stays
            for f in fr[pos[i] + 1:pos[k]]:
                out[int(f)] = ballm[f]
        elif pos[k] - pos[i] <= fill:
            for f in fr[pos[i] + 1:pos[k]]:
                a = (times[f] - T[i]) / (T[k] - T[i])
                out[int(f)] = (X[i, 0] + a * (X[k, 0] - X[i, 0]), X[i, 1] + a * (X[k, 1] - X[i, 1]), "filled")
    log(f"ball: {n - len(keep)} of {n} sightings were somewhere the ball could not have got to, dropped")
    return out


def run(video, S, teams, colours, path, out, cfg, log=print):
    fps = S["fps"]
    Hs = homographies(video, S, out, cfg, log)
    path[:] = ball_on_pitch(S, Hs, path, cfg, log)

    # ---- players in metres (feet = bottom centre of the box) ----
    pos = defaultdict(list)  # tid -> [(frame, t, x, y)]
    role = {}
    for r in S["rows"]:
        f, t, tid = r[0], r[1], r[3]
        role.setdefault(tid, defaultdict(int))[r[9] if len(r) > 9 else "player"] += 1
        h = Hs.get(f)
        if h is None:
            continue
        x, y = pitch.to_pitch(h[0], [((r[4] + r[6]) / 2, r[7])])[0]
        pos[tid].append((f, t, x, y))
    role = {t: max(c.items(), key=lambda kv: kv[1])[0] for t, c in role.items()}
    team = dict(teams)

    # ---- people outside the lines (staff, subs, ball boys) ----
    off = 0
    for tid, p in pos.items():
        a = np.array([(x, y) for _, _, x, y in p])
        outside = (a[:, 0] < -1.5) | (a[:, 0] > L + 1.5) | (a[:, 1] < -1.5) | (a[:, 1] > W + 1.5)
        if outside.mean() > 0.5:
            team[tid], role[tid] = "other", "off_pitch"
            off += 1

    # team shirt colours (median of each team's outfield tracks)
    feats = S.get("feats", {})
    def team_colour(tm):
        fs = [np.median(np.array(feats[t]), axis=0) for t in pos if team.get(t) == tm and feats.get(t)
              and role.get(t) != "off_pitch"]
        return np.median(np.array(fs), axis=0) if fs else None
    ca, cb = team_colour("A"), team_colour("B")
    gap = float(np.linalg.norm(ca - cb)) if ca is not None and cb is not None else None

    # ---- goalkeepers: model says so, or anyone living deep in a penalty box (any kit colour) ----
    cand = set()
    for tid, p in pos.items():
        if role.get(tid) in ("off_pitch", "referee") or len(p) < 5:
            continue
        a = np.array([(x, y) for _, _, x, y in p])
        # living inside a penalty box (keepers step out to the penalty spot and beyond when their team attacks)
        in_box = ((a[:, 0] < BOX_L) | (a[:, 0] > L - BOX_L)) & (a[:, 1] > 13.84) & (a[:, 1] < W - 13.84)
        if role.get(tid) == "goalkeeper" or (len(p) >= 20 and in_box.mean() > 0.6):
            cand.add(tid)
    model_gk = {t for t in cand if role.get(t) == "goalkeeper"}
    # which team defends the left goal? offside logic: near a goal, the deepest outfield player is
    # almost always a defender. Vote over every frame.
    by_frame = defaultdict(lambda: {"A": [], "B": []})
    for tid, p in pos.items():
        tm = team.get(tid)
        if tm in ("A", "B") and tid not in cand and role.get(tid) != "off_pitch":
            for f, _, x, y in p:
                if -1 < y < W + 1:
                    by_frame[f][tm].append(x)
    vote = defaultdict(int)  # +1: A defends left, -1: B defends left
    for f, d in by_frame.items():
        la, lb = [x for x in d["A"] if x < L / 2], [x for x in d["B"] if x < L / 2]
        if len(la) >= 2 and len(lb) >= 2:
            vote["left"] += 1 if min(la) < min(lb) else -1
        ra, rb = [x for x in d["A"] if x > L / 2], [x for x in d["B"] if x > L / 2]
        if len(ra) >= 2 and len(rb) >= 2:
            vote["left"] += -1 if max(ra) > max(rb) else 1
    left_team = "A" if vote["left"] >= 0 else "B"
    # which team defends the left goal, minute by minute (ends swap at half-time): +/- votes per minute,
    # smoothed over 7 minutes, falling back to the whole-video answer
    per_min = defaultdict(int)
    for f, d in by_frame.items():
        la, lb = [x for x in d["A"] if x < L / 2], [x for x in d["B"] if x < L / 2]
        if len(la) >= 2 and len(lb) >= 2:
            per_min[int(f / fps // 60)] += 1 if min(la) < min(lb) else -1
    left_at = {}
    if per_min:
        for m in range(max(per_min) + 1):
            v = sum(per_min.get(m + k, 0) for k in range(-3, 4))
            left_at[m] = "A" if v > 0 else "B" if v < 0 else left_team
    right_team = "B" if left_team == "A" else "A"
    # who is nearest each goal line, frame by frame (any team, on the pitch)
    everyone = defaultdict(list)  # frame -> [(tid, x)]
    for tid, p in pos.items():
        # team players and keeper candidates only: no referees / linesmen (they stand level with the last
        # defender), no flickers or ball boys
        if (team.get(tid) in ("A", "B") or tid in cand) and role.get(tid) not in ("off_pitch", "referee") and len(p) >= 10:
            for f, _, x, y in p:
                if -1 < x < L + 1 and -1 < y < W + 1:
                    everyone[f].append((tid, x))

    def deepest_share(tid, left):
        n = k = 0
        for f, _, x, _ in pos[tid]:
            side = [(t, xx) for t, xx in everyone.get(f, []) if (xx < L / 2) == left]
            if len(side) >= 2:
                n += 1
                k += min(side, key=lambda v: v[1] if left else -v[1])[0] == tid
        return k / n if n else 1.0

    gk = 0
    for tid in cand:
        xs = np.array([x for _, _, x, _ in pos[tid]])
        mx = float(np.median(xs))
        own = left_team if mx < L / 2 else right_team
        ok = tid in model_gk
        if not ok and gap and feats.get(tid):
            c = np.median(np.array(feats[tid]), axis=0)
            d = min(np.linalg.norm(c - ca), np.linalg.norm(c - cb)) / gap
            odd_kit = d >= 0.3                      # kit unlike both teams
            dur = pos[tid][-1][1] - pos[tid][0][1]
            near_goal = min(mx, L - mx) < 12.0
            wrong_colour_at_home = team.get(tid) in ("A", "B") and team.get(tid) != own and near_goal and dur >= 10
            # and he must be the last man: nearest his goal line most of the time (attackers waiting in
            # the box, or a referee, still have the keeper behind them)
            ok = (odd_kit or wrong_colour_at_home) and deepest_share(tid, mx < L / 2) >= 0.5
        if ok:
            team[tid] = own
            role[tid] = "goalkeeper"
            gk += 1
    log(f"stage 2: team {left_team} defends the left goal (vote {vote['left']:+d})")

    # ---- 'other' tracks on the pitch whose shirt is close to a team colour: give them that team ----
    fixed = 0
    if ca is not None and cb is not None:
        gap = np.linalg.norm(ca - cb)
        for tid in pos:
            if team.get(tid) != "other" or role.get(tid) in ("off_pitch", "referee", "goalkeeper") or not feats.get(tid):
                continue
            c = np.median(np.array(feats[tid]), axis=0)
            da, db = np.linalg.norm(c - ca), np.linalg.norm(c - cb)
            chroma = lambda v: float(np.hypot(v[1] - 128, v[2] - 128))  # how colourful (0 = white/grey/black)
            near = ca if da < db else cb
            # e.g. a red referee shirt vs a white or navy kit; skipped when a trained model already said "player"
            if cfg.detector == "yolo" and abs(chroma(c) - chroma(near)) > 25:
                continue
            if min(da, db) < 0.45 * gap:
                team[tid] = "A" if da < db else "B"
                fixed += 1
    log(f"stage 2: {off} people off the pitch removed, {gk} goalkeepers given a team, {fixed} 'other' players given a team")

    # ---- smoothed positions, speed and distance ----
    smooth = {}
    dist = defaultdict(float)
    for tid, p in pos.items():
        if role.get(tid) == "off_pitch" or len(p) < 3:
            continue
        a = np.array([(t, x, y) for _, t, x, y in p])
        k = 5 if len(a) >= 5 else 3
        ker = np.ones(k) / k
        xs = np.convolve(np.pad(a[:, 1], k // 2, mode="edge"), ker, "valid")
        ys = np.convolve(np.pad(a[:, 2], k // 2, mode="edge"), ker, "valid")
        dt = np.diff(a[:, 0])
        step = np.hypot(np.diff(xs), np.diff(ys))
        sp = np.where((dt > 0) & (dt < 1.0), step / np.maximum(dt, 1e-6), np.nan)
        sp[sp > MAX_SPEED] = np.nan
        dist[tid] = float(np.nansum(np.where(np.isfinite(sp), step, 0)))
        speed = np.r_[sp[:1], sp] if len(sp) else np.array([np.nan])
        smooth[tid] = [(f, t, x, y, s) for (f, t, _, _), x, y, s in zip(p, xs, ys, speed)]

    # ---- per analysed frame: players (interpolated) and ball, in metres ----
    frames = [bf["f"] for bf in S["ballframes"]]
    at = defaultdict(list)  # frame -> [(tid, x, y, speed)]
    inside = lambda x, y: -1.0 <= x <= L + 1.0 and -1.0 <= y <= W + 1.0
    for tid, p in smooth.items():
        if len(p) < 5:  # under ~1 s: flicker / false detection
            continue
        for (fa, _, xa, ya, sa), (fb, _, xb, yb, sb) in zip(p, p[1:]):
            if fb - fa > fps * 1.0:
                continue
            for f in range(fa, fb, S["bstep"]):
                u = (f - fa) / (fb - fa)
                x, y = xa + u * (xb - xa), ya + u * (yb - ya)
                if inside(x, y):
                    at[f].append((tid, x, y, sa))
        f, _, x, y, s = p[-1]
        if inside(x, y):
            at[f].append((tid, x, y, s))
    # the same player detected twice: same team, under 0.8 m apart -> keep one
    for f, lst in at.items():
        keep = []
        for it in sorted(lst, key=lambda v: -len(smooth[v[0]])):
            if all(not (team.get(it[0]) == team.get(k[0]) and np.hypot(it[1] - k[1], it[2] - k[2]) < 0.8) for k in keep):
                keep.append(it)
        at[f] = keep
    ballm = {}
    for bf, b in zip(S["ballframes"], path):
        h = Hs.get(bf["f"])
        if b and h is not None:
            ballm[bf["f"]] = tuple(pitch.to_pitch(h[0], [b[:2]])[0]) + (b[2],)
    clean = one_ball(ballm, {bf["f"]: bf["t"] for bf in S["ballframes"]}, log)
    for i, bf in enumerate(S["ballframes"]):  # the picture path must tell the same story (ball.csv, clips, check video)
        f = bf["f"]
        if f in ballm and f not in clean:
            path[i] = None
        elif f in clean and clean[f] is not ballm.get(f):
            path[i] = tuple(pitch.to_image(Hs[f][0], [clean[f][:2]])[0]) + ("filled",)
    ballm = clean

    # ---- possession ----
    poss = []
    holder, cand, cand_n, last_near_t, team_poss = None, None, 0, -1e9, None
    team_cand, team_cand_t = None, None
    for bf in S["ballframes"]:
        f, t = bf["f"], bf["t"]
        b = ballm.get(f)
        near, d_near = None, None
        if b is not None:
            best = None
            for tid, x, y, _ in at.get(f, []):
                if team.get(tid) not in ("A", "B"):
                    continue
                d = np.hypot(x - b[0], y - b[1])
                if best is None or d < best[1]:
                    best = (tid, d)
            if best and best[1] <= POSS_DIST:
                near, d_near = best
        if near is not None:
            last_near_t = t
            if near == holder:
                cand, cand_n = None, 0
            elif near == cand:
                cand_n += 1
            else:
                cand, cand_n = near, 1
            if cand is not None and (holder is None or cand_n >= POSS_CONFIRM):
                holder, cand, cand_n = cand, None, 0
        elif t - last_near_t > POSS_RELEASE_S:
            holder = None
        if holder is not None:  # sticky team possession: a touch or a run past the ball does not flip it
            ht = team.get(holder)
            if team_poss is None or ht == team_poss:
                team_poss, team_cand = ht, None
            elif team_cand != ht:
                team_cand, team_cand_t = ht, t
            elif t - team_cand_t >= POSS_TEAM_S:
                team_poss, team_cand = ht, None
        poss.append((f, round(t, 3), holder or "", team.get(holder, "") if holder else "", team_poss or "",
                     "" if b is None else round(b[0], 2), "" if b is None else round(b[1], 2),
                     "" if d_near is None else round(float(d_near), 2)))
    cnt = defaultdict(int)
    for row in poss:
        if row[4]:
            cnt[row[4]] += 1
    tot = max(1, cnt["A"] + cnt["B"])
    log(f"possession: A {100 * cnt['A'] / tot:.0f}%  B {100 * cnt['B'] / tot:.0f}%  "
        f"(ball placed on the pitch in {len(ballm)} of {len(frames)} frames)")

    # ---- files ----
    with open(out / "ball.csv", "w", newline="") as fh:  # again: the path may have changed (ball_on_pitch)
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "segment", "x", "y", "kind"])
        for bf, p in zip(S["ballframes"], path):
            w.writerow([bf["f"], round(bf["t"], 3), bf["seg"], *(("%.1f" % p[0], "%.1f" % p[1], p[2]) if p else ("", "", "none"))])
    with open(out / "positions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "track_id", "team", "role", "x_m", "y_m", "speed_mps"])
        for tid, p in smooth.items():
            for f, t, x, y, s in p:
                w.writerow([f, round(t, 3), tid, team.get(tid, "other"), role.get(tid, "player"), round(x, 2), round(y, 2),
                            "" if not np.isfinite(s) else round(float(s), 2)])
    with open(out / "possession.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "holder_track", "holder_team", "team_in_possession", "ball_x_m", "ball_y_m", "dist_m"])
        w.writerows(poss)
    with open(out / "pitch.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "source", "fit_error_m", *[f"h{i}" for i in range(9)]])
        for f in frames:
            if f in Hs:
                H, srcn, err = Hs[f]
                w.writerow([f, srcn, "" if err is None else round(err, 3), *[f"{v:.6g}" for v in H.ravel()]])
    with open(out / "tracklets.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["track_id", "team", "role", "detections", "first_s", "last_s", "distance_m", "shirt_number", "player_name"])
        for tid, p in sorted(pos.items()):
            w.writerow([tid, team.get(tid, "other"), role.get(tid, "player"), len(p), p[0][1], p[-1][1],
                        round(dist.get(tid, 0.0), 1), "", ""])
    return dict(Hs=Hs, team=team, role=role, at=at, ballm=ballm, poss={r[0]: r for r in poss}, share=(cnt["A"], cnt["B"]),
                left_team=left_team, left_at=left_at)


def _poss_box(img, nA, nB, colours, dt):
    """TV-style box: each team's time on the ball (mm:ss) and possession % bar."""
    x0, y0, w, h = 16, 16, 300, 86
    roi = img[y0:y0 + h, x0:x0 + w]
    roi[:] = cv2.addWeighted(roi, 0.3, np.full_like(roi, 245), 0.7, 0)
    tot = max(1, nA + nB)
    put = lambda t, p, s=0.55, c=(30, 30, 30), th=1: cv2.putText(img, t, p, cv2.FONT_HERSHEY_SIMPLEX, s, c, th, cv2.LINE_AA)
    put("Ball possession", (x0 + 10, y0 + 22), 0.6, (20, 20, 20), 2)
    for k, (tm, n) in enumerate((("A", nA), ("B", nB))):
        col = colours.get(tm, (200, 200, 200))
        cx = x0 + 10 + k * 145
        cv2.rectangle(img, (cx, y0 + 32), (cx + 26, y0 + 50), col, -1)
        cv2.rectangle(img, (cx, y0 + 32), (cx + 26, y0 + 50), (40, 40, 40), 1)
        secs = int(n * dt)
        put(f"{tm}  {secs // 60:02d}:{secs % 60:02d}", (cx + 32, y0 + 47))
    bx, by, bw = x0 + 10, y0 + 60, w - 20
    cv2.rectangle(img, (bx, by), (bx + bw, by + 16), colours.get("B", (255, 255, 255)), -1)
    cv2.rectangle(img, (bx, by), (bx + int(bw * nA / tot), by + 16), colours.get("A", (0, 0, 0)), -1)
    cv2.rectangle(img, (bx, by), (bx + bw, by + 16), (40, 40, 40), 1)
    put(f"{100 * nA / tot:.0f}%", (bx + 4, by + 13), 0.45, (255, 255, 255), 2)
    put(f"{100 * nB / tot:.0f}%", (bx + bw - 40, by + 13), 0.45, (255, 255, 255), 2)
    put(f"{100 * nA / tot:.0f}%", (bx + 4, by + 13), 0.45, (0, 0, 0), 1)
    put(f"{100 * nB / tot:.0f}%", (bx + bw - 40, by + 13), 0.45, (0, 0, 0), 1)


_CODEC = None


def _codec(crf):
    """The graphics card's own H.264 encoder when this ffmpeg can really use it (tried once), else libx264."""
    global _CODEC
    if _CODEC is None:
        import os
        import subprocess
        _CODEC = os.environ.get("DSV_CODEC")
    if _CODEC is None:
        r = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=1920x1080:r=15:d=0.5", "-c:v", "h264_nvenc",
                            "-f", "null", "-"], capture_output=True)
        _CODEC = "nvenc" if r.returncode == 0 else "x264"
    if _CODEC == "nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]


class _H264Writer:
    """Frames straight to ffmpeg's H.264 (sharp, plays everywhere). OpenCV's mp4v was blurry and
    then had to be re-encoded, losing quality twice. Falls back to mp4v if ffmpeg is missing."""
    def __init__(self, path, fps, size, crf=23):
        import shutil, subprocess
        self.p = None
        if shutil.which("ffmpeg"):
            w, h = size
            self.p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                       "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-", *_codec(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                                      stdin=subprocess.PIPE)
        else:
            self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, img):
        if self.p:
            self.p.stdin.write(np.ascontiguousarray(img).tobytes())
        else:
            self.vw.write(img)

    def release(self):
        if self.p:
            self.p.stdin.close()
            if self.p.wait():
                raise RuntimeError("ffmpeg could not write the check video")
        else:
            self.vw.release()


def _render_part(a):
    cv2.setNumThreads(1)
    render(*a[:6], log=lambda *_: None, part=a[6])


def render_parallel(video, S, R, colours, path, out, workers, log=print):
    """The check video in `workers` stretches at once, joined without encoding again."""
    import multiprocessing as mp
    import subprocess
    from concurrent.futures import ProcessPoolExecutor
    fps, bstep = S["fps"], S["bstep"]
    f0, f1 = S["range"]
    f0 -= f0 % bstep
    nA = nB = 0  # clocks shown on screen, as they stand at the start of each stretch
    f3 = {"A": 0, "B": 0}
    cuts = [f0 + (f1 - f0) * i // workers // bstep * bstep for i in range(workers)] + [f1]
    start = {}
    for f in range(f0, f1, bstep):
        if f in cuts:
            start[f] = (nA, nB, dict(f3))
        pr = R["poss"].get(f)
        if pr and pr[4]:
            nA += pr[4] == "A"
            nB += pr[4] == "B"
        _tilt(f3, pr, R["ballm"].get(f), R, f, fps)
    jobs = []
    for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
        lo, hi = a - int(4 * fps), b + int(3 * fps)
        inn = lambda d: {f: v for f, v in d.items() if lo <= f < hi}
        s = dict(fps=fps, bstep=bstep, range=(a, b), rows=[r for r in S["rows"] if lo <= r[0] < hi],
                 ballframes=[dict(f=bf["f"]) for bf in S["ballframes"] if lo <= bf["f"] < hi])
        pp = [p for bf, p in zip(S["ballframes"], path) if lo <= bf["f"] < hi]
        r = dict(R, Hs=dict.fromkeys(f for f in R["Hs"] if lo <= f < hi), at=inn(R["at"]), ballm=inn(R["ballm"]), poss=inn(R["poss"]))
        jobs.append((video, s, r, colours, pp, out, (out / f"check_{k}.mp4", start[a])))
    import os
    for attempt in (1, 2):
        try:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
                list(ex.map(_render_part, jobs))
            break
        except Exception as e:
            if attempt == 2 or os.environ.get("DSV_CODEC") == "x264":
                raise
            log(f"check video: {type(e).__name__}, trying again with the ordinary encoder")
            os.environ["DSV_CODEC"] = "x264"
    lst = out / "check_parts.txt"
    lst.write_text("".join(f"file '{j[6][0].resolve()}'\n" for j in jobs))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart",
                    str(out / "check_video.mp4")], check=True)
    for j in jobs:
        j[6][0].unlink()
    lst.unlink()
    log("check video with radar written")


def _tilt(f3, pr, bm, R, fi, fps):
    """Field tilt: counts a frame of possession in the opponents' final third."""
    if pr and pr[4] in ("A", "B") and bm:
        lt = R.get("left_at", {}).get(int(fi / fps // 60), R.get("left_team", "A"))
        if (bm[0] > 2 * L / 3) if pr[4] == lt else (bm[0] < L / 3):
            f3[pr[4]] += 1


def render(video, S, R, colours, path, out, log=print, max_w=1920, part=None):
    """Check video with radar mini-map, possession bar and speed labels."""
    fps, bstep = S["fps"], S["bstep"]
    by_tid = defaultdict(list)
    for r in S["rows"]:
        by_tid[r[3]].append((r[0], np.array(r[4:8])))
    boxes = defaultdict(dict)
    for tid, lst in by_tid.items():
        for (fa, ba), (fb, bb) in zip(lst, lst[1:]):
            for f in range(fa, fb, bstep):
                boxes[f][tid] = ba + (f - fa) / (fb - fa) * (bb - ba)
        boxes[lst[-1][0]][tid] = lst[-1][1]
    speed_at = {f: {tid: s for tid, _, _, s in v} for f, v in R["at"].items()}
    ballpx = {bf["f"]: b for bf, b in zip(S["ballframes"], path)}
    base = radar_base()
    team, role = R["team"], R["role"]
    cap = cv2.VideoCapture(str(video))
    f0, f1 = S["range"]
    f0 -= f0 % bstep
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    Wd, Hd = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sc = min(1.0, max_w / Wd)
    sz = (int(Wd * sc) // 2 * 2, int(Hd * sc) // 2 * 2)  # H.264 needs even sizes
    vw = _H264Writer(part[0] if part else out / "check_video.mp4", fps / bstep, sz)
    nA, nB, f3 = part[1] if part else (0, 0, {"A": 0, "B": 0})
    from collections import deque
    trail, trail_frames = deque(), int(3.0 * fps)  # last 3 s of the ball
    def follow(fi, bm):
        # ball trail: only real sightings, and a break wherever the ball would have to jump (a wrong
        # detection) or was lost for a while: no made-up passes across the pitch
        if bm and len(bm) > 2 and bm[2] == "seen":
            if trail and trail[-1] is not None:
                pf, px, py = trail[-1]
                gapf = (fi - pf) / bstep
                if gapf > 4 or np.hypot(bm[0] - px, bm[1] - py) > 3.5 * gapf:  # > ~45 m/s or 0.3 s lost
                    trail.append(None)
            trail.append((fi, bm[0], bm[1]))
        while trail and (trail[0] is None or fi - trail[0][0] > trail_frames):
            trail.popleft()
    if part:
        for f in range(f0 - int(4 * fps) // bstep * bstep, f0, bstep):
            follow(f, R["ballm"].get(f))
    fi = f0
    while fi < f1:
        if not cap.grab():
            break
        if fi % bstep:
            fi += 1
            continue
        _, img = cap.retrieve()
        pr = R["poss"].get(fi)
        holder = pr[2] if pr else ""
        if pr and pr[4]:
            nA += pr[4] == "A"
            nB += pr[4] == "B"
        shown = {v[0] for v in R["at"].get(fi, [])}
        for tid, box in boxes.get(fi, {}).items():
            if role.get(tid) == "off_pitch" or (fi in R["Hs"] and tid not in shown):
                continue
            col = colours.get(team.get(tid, "other"), (170, 170, 170))
            x1, y1, x2, y2 = box
            cx, w = int((x1 + x2) / 2), max(6, int(x2 - x1))
            cv2.ellipse(img, (cx, int(y2)), (w // 2 + 2, max(3, int(0.35 * w / 2) + 2)), 0, -45, 235, col, 2, cv2.LINE_AA)
            if tid == holder and pr and pr[7] != "":
                cv2.drawMarker(img, (cx, int(y1) - 10), (0, 0, 255), cv2.MARKER_TRIANGLE_DOWN, 16, 3, cv2.LINE_AA)
            s = speed_at.get(fi, {}).get(tid)
            lab = f"{tid}" + (f" {s * 3.6:.0f}km/h" if s is not None and np.isfinite(s) else "")
            cv2.putText(img, lab, (cx - 14, int(y2) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, lab, (cx - 14, int(y2) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        b = ballpx.get(fi)
        bm = R["ballm"].get(fi)
        follow(fi, bm)
        if b:
            cv2.drawMarker(img, (int(b[0]), int(b[1]) - 12), (0, 255, 0), cv2.MARKER_TRIANGLE_DOWN, 12, 2, cv2.LINE_AA)
        # radar
        pl = [(x, y, team.get(tid, "other"), role.get(tid, "player")) for tid, x, y, _ in R["at"].get(fi, [])
              if role.get(tid) != "off_pitch"]
        lt = R.get("left_at", {}).get(int(fi / fps // 60), R.get("left_team", "A"))
        _tilt(f3, pr, bm, R, fi, fps)
        ft = max(1, f3["A"] + f3["B"])
        rd = radar(base, pl, bm[:2] if bm else None, colours,
                   trail=[None if it is None else (it[1], it[2]) for it in trail], shape=True, left_team=lt,
                   tilt=(100 * f3["A"] / ft, 100 * f3["B"] / ft))
        if fi not in R["Hs"]:
            cv2.putText(rd, "no pitch view", (10, rd.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        rs = min(1.0, (Wd * 0.34) / rd.shape[1])
        rd = cv2.resize(rd, None, fx=rs, fy=rs, interpolation=cv2.INTER_AREA)
        y0, x0 = 12, Wd - rd.shape[1] - 12
        img[y0:y0 + rd.shape[0], x0:x0 + rd.shape[1]] = cv2.addWeighted(img[y0:y0 + rd.shape[0], x0:x0 + rd.shape[1]], 0.1, rd, 0.9, 0)
        # possession box: time on the ball per team and share
        _poss_box(img, nA, nB, colours, bstep / fps)
        if (img.shape[1], img.shape[0]) != sz:
            img = cv2.resize(img, sz, interpolation=cv2.INTER_AREA)
        vw.write(img)
        fi += 1
    vw.release()
    log("check video with radar written")

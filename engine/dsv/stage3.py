"""Stage 3 (part 1): halves, attacking direction, team totals, field tilt, timelines, heat maps.

Works only on the CSVs from stages 1-2 (no video needed):
    python -m dsv.stage3 RESULTS_FOLDER [--k1 MIN --k2 MIN --end MIN]
Kick-off times are found automatically; pass them (video minutes) to override.
Writes halves.json, team_stats.csv, timeline.csv, report.png and summary.txt (small, to share).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

L, W = 105.0, 68.0
NAME = {"A": "Team A", "B": "Team B"}
COL = {"A": "#2f6fdf", "B": "#e0602f"}


def view_ok(H, w=1280, h=720):
    """The lower part of the picture must map to a real patch of pitch: not flipped, not squashed to a line."""
    import cv2
    q = np.array([[[0.1 * w, 0.5 * h], [0.9 * w, 0.5 * h], [0.9 * w, 0.95 * h], [0.1 * w, 0.95 * h]]], np.float64)
    try:
        m = cv2.perspectiveTransform(q, H)[0]
    except cv2.error:
        return False
    if not np.all(np.isfinite(m)):
        return False
    x, y = m[:, 0], m[:, 1]
    area = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    sides = np.linalg.norm(m - np.roll(m, -1, axis=0), axis=1)
    return bool(30 < abs(area) < 1.5 * L * W and sides.min() > 3 and sides.max() < 2.5 * L)


def _side_votes(o):
    """Per frame: +1/-1 votes that team A defends the LEFT goal (offside logic on the deepest players)."""
    rows = []
    for fr, g in o.groupby("frame", sort=True):
        a, b = g.x_m[g.team == "A"], g.x_m[g.team == "B"]
        if len(a) < 3 or len(b) < 3:
            continue
        s = 0
        if min(a.min(), b.min()) < 30:
            s += 1 if a.min() < b.min() else -1
        if max(a.max(), b.max()) > 75:
            s += -1 if a.max() > b.max() else 1
        if s:
            rows.append((g.time_s.iloc[0], s))
    return pd.DataFrame(rows, columns=["t", "s"])


def _kickoffs(o, strays=None):
    """Frames where the two teams stand in opposite halves (kick-off shape). Returns t (s), side 'L' (A on left)."""
    out = []
    for fr, g in o.groupby("frame", sort=True):
        a, b = g.x_m[g.team == "A"], g.x_m[g.team == "B"]
        if len(a) < 4 or len(b) < 4 or len(a) + len(b) < 12 or g.x_m.max() - g.x_m.min() < 20:
            continue
        # every player in his own half (one stray allowed: one wrongly coloured player or a referee counted as a
        # player used to stop a goal's kick-off from being seen, and with it the goal)
        wl = int((a >= 53.5).sum() + (b <= 51.5).sum())
        wr = int((a <= 51.5).sum() + (b >= 53.5).sum())
        n = len(a) + len(b)
        if min(wl, wr) <= ((1 if n >= 14 else 0) if strays is None else strays) and wl != wr:
            out.append((g.time_s.iloc[0], "L" if wl < wr else "R"))
    return pd.DataFrame(out, columns=["t", "side"])


def _clusters(k, gap=2.0):
    """Group kick-off-shape frames that are close in time; keep groups that mostly agree on the side."""
    if not len(k):
        return pd.DataFrame(columns=["t", "side", "n"])
    grp = (k.t.diff() > gap).cumsum()
    rows = []
    for _, g in k.groupby(grp):
        side = g.side.mode()[0]
        if (g.side == side).mean() >= 0.8:
            rows.append((g.t.iloc[0], side, len(g)))
    return pd.DataFrame(rows, columns=["t", "side", "n"])


def find_halves(pos, extras, log=print):
    o = pos[pos.team.isin(["A", "B"]) & (pos.role == "player") & pos.x_m.between(0, L) & pos.y_m.between(0, W)]
    v = _side_votes(o)
    v["m"] = (v.t // 60).astype(int)
    pm = v.groupby("m").s.sum()
    mins = pm.index.values
    # change point: the minute that best splits the votes into one sign before and the other after
    best, c = -1e9, None
    cs = pm.cumsum().values
    tot = cs[-1]
    for i in range(5, len(mins) - 5):
        sc = abs(cs[i] - (tot - cs[i]))
        if sc > best:
            best, c = sc, mins[i] + 1
    pre, post = (pm.loc[:c - 1].sum(), pm.loc[c:].sum()) if c is not None else (pm.sum(), 0)
    two_halves = pre * post < 0 and min(abs(pre), abs(post)) > 0.2 * max(abs(pre), abs(post))
    h1_left = "A" if (pre if two_halves else pm.sum()) >= 0 else "B"
    side1 = "L" if h1_left == "A" else "R"
    k = _clusters(_kickoffs(o))
    if two_halves:
        k2c = k[(k.side != side1) & (k.n >= 5) & k.t.between((c - 4) * 60, (c + 8) * 60)]
        k2 = float(k2c.t.min()) if len(k2c) else c * 60.0
    else:  # one half only (e.g. a first-half video): the ends never swap
        k2 = float(pos.time_s.max()) + 1
        log("halves: no change of ends found, treating the video as one half")
    gt = extras[extras.cls == "gametime"]
    k1 = None
    if len(gt):  # the match clock appears on the scoreboard at kick-off: first run of 3+ minutes with it on screen
        per = gt.groupby((gt.t // 60).astype(int)).size()
        on = [m for m in per.index if per.get(m, 0) >= 10]
        for m in on:
            if sum(per.get(m + i, 0) >= 10 for i in range(8)) >= 7 and m * 60 < k2 - 20 * 60:
                k1 = float(gt.t[(gt.t >= m * 60)].min())
                break
    if k1 is None:
        k1c = k[(k.side == side1) & (k.n >= 2) & (k.t < k2 - 20 * 60)]
        k1 = float(k1c.t.min()) if len(k1c) else float(pos.time_s.min())
    # the end of the match: the last minute in which the clock is on screen again and again. One stray "clock" box
    # (a board, a banner) used to end the match right there. The players' own last minute is the other witness.
    end = float(pos.time_s.max())
    if len(gt):
        per = gt.groupby((gt.t // 60).astype(int)).size()
        on = [m for m in per.index if per[m] >= 10]
        if len(on) >= 10 and max(on) * 60 > max(k1 + 20 * 60, 0.6 * end):
            end = float(gt.t[gt.t < (max(on) + 1) * 60].max())
    if not two_halves:
        end = k2 - 1
    # half-time: the first half ends before the break, not at the second-half kick-off. The break is the
    # longest stretch (60 s+) between 40 min after kick-off and the 2nd-half kick-off with play stopped:
    # few players on the pitch. Without a visible break (edited out), the first half runs to the 2nd kick-off.
    h1_end = k2
    if two_halves:
        w = o[o.time_s.between(k1 + 40 * 60, k2)]
        if len(w):
            per = w.groupby("frame").size()
            tf = w.groupby("frame").time_s.first()
            b = (tf // 5).astype(int)
            busy = per.groupby(b).mean().reindex(range(int((k1 + 40 * 60) // 5), int(k2 // 5) + 1)).fillna(0) >= 8
            best, cur = (0, None), None
            for i, ok in busy.items():
                if not ok:
                    cur = cur if cur is not None else i
                    if (i - cur + 1) > best[0]:
                        best = (i - cur + 1, cur)
                else:
                    cur = None
            if best[0] * 5 >= 60:
                h1_end = float(best[1] * 5)
                log(f"halves: half-time break from {h1_end / 60:.1f} min ({best[0] * 5 / 60:.1f} min long)")
    log(f"halves: kick-off {k1 / 60:.1f} min, 2nd half {k2 / 60:.1f} min, end {end / 60:.1f} min (video time); "
        f"team {h1_left} defends the left goal in the 1st half")
    # other restarts from the centre spot inside a half are likely goals (the team that conceded kicks off)
    side2 = "R" if side1 == "L" else "L"
    rs = k[(k.n >= 5) & (((k.t > k1 + 60) & (k.t < h1_end - 60) & (k.side == side1)) |
                         ((k.t > k2 + 60) & (k.t < end) & (k.side == side2)))]
    restarts = [round(float(t), 1) for t in rs.t]
    if restarts:
        log("possible goals (centre restarts) at video min: " + ", ".join(f"{t / 60:.1f}" for t in restarts))
    return dict(k1=k1, h1_end=h1_end, k2=k2, end=end, h1_left=h1_left, restarts=restarts)


def soft_restarts(pos, ps, H, log=print):
    """Kick-offs after a goal that the strict shape test misses because some players carry the wrong team. Up to 3 may
    stand in the wrong half when TWO other clues agree: the ball lies near the centre spot at that moment, and it
    was in a goal mouth 15-150 s before. Adds them to H["restarts"]; H["restart_clues"] says what each one rests on."""
    clues = {r: ["both teams in their own halves"] for r in H.get("restarts", [])}
    o = pos[pos.team.isin(["A", "B"]) & (pos.role == "player") & pos.x_m.between(0, L) & pos.y_m.between(0, W)]
    side1 = "L" if H["h1_left"] == "A" else "R"
    k = _clusters(_kickoffs(o, strays=3))
    t, bx, by = ps.time_s.values, ps.ball_x_m.values, ps.ball_y_m.values
    centre = np.hypot(bx - L / 2, by - W / 2)
    mouth = (np.minimum(np.abs(bx), np.abs(bx - L)) < 6) & (np.abs(by - W / 2) < 9)
    for c in k[k.n >= 10].itertuples():  # ~2 s in shape: a passing moment of open play is shorter
        half1 = c.t < H["k2"]
        if not ((H["k1"] + 60 < c.t < H.get("h1_end", H["k2"]) - 60) or (H["k2"] + 60 < c.t < H["end"])):
            continue
        if c.side != (side1 if half1 else ("R" if side1 == "L" else "L")) or any(abs(c.t - r) < 90 for r in clues):
            continue
        near = (t > c.t - 2) & (t < c.t + 8)
        before = (t > c.t - 150) & (t < c.t - 15)
        if (centre[near] < 4).sum() >= 4 and np.nanmin(centre[near]) < 1.2 and mouth[before].sum() >= 3:
            clues[round(float(c.t), 1)] = ["most players in their own halves", "ball on the centre spot", "ball in a goal mouth before"]
            log(f"possible goal (several clues): restart at video {c.t / 60:.1f} min")
    H["restarts"] = sorted(clues)
    H["restart_clues"] = {str(k): v for k, v in sorted(clues.items())}
    return H


def find_goals(ps, H, log=print):
    """Possible goals: a restart from the centre spot inside a half, with the ball close to a goal mouth
    15-150 s before it. The team that kicks off conceded. Confirm with the scoreboard."""
    out = []
    for r in H.get("restarts", []):
        half = 1 if r < H["k2"] else 2
        w = ps[ps.time_s.between(r - 150, r - 15)].dropna(subset=["ball_x_m"])
        # the team that kicks off conceded: the team on the ball for most of the first seconds of the restart
        # (not the very first frame, which is often the opponent standing nearest the spot)
        ko = ps[ps.time_s.between(r - 1, r + 6)].team_in_possession.dropna()
        by_ko = None if not len(ko) else ("B" if ko.mode()[0] == "A" else "A")
        # better witness: the goal the ball was last in before the restart. Whoever attacks that goal scored
        # (an own goal too). The kick-off team is only asked when the ball was not seen in either goal mouth
        inl, inr = [w.time_s[((w.ball_x_m - gx).abs() < 3) & ((w.ball_y_m - W / 2).abs() < 6)] for gx in (0.0, L)]
        tl, tr = inl.max() if len(inl) >= 2 else -1, inr.max() if len(inr) >= 2 else -1
        if max(tl, tr) > 0:
            a_right = bool(_attack_right(np.array(["A"]), np.array([half]), H)[0])
            scorer = "A" if (tr > tl) == a_right else "B"
        elif by_ko:
            scorer = by_ko
        else:
            continue
        right = bool(_attack_right(np.array([scorer]), np.array([half]), H)[0])
        gx = L if right else 0.0
        near = w[((w.ball_x_m - gx).abs() < 8) & (w.ball_y_m - W / 2).abs().lt(14)]
        g = near.iloc[-1] if len(near) else pd.Series(dict(time_s=r - 60, ball_x_m=gx, ball_y_m=W / 2))
        # where the move ended: the ball 1-2 s before it reached the goal mouth
        pre = w[w.time_s.between(g.time_s - 2, g.time_s - 0.8)]
        sx, sy = (pre.ball_x_m.iloc[0], pre.ball_y_m.iloc[0]) if len(pre) else (g.ball_x_m, g.ball_y_m)
        if abs(sx - gx) > 35:  # the ball track jumped: keep the goal-mouth point
            sx, sy = g.ball_x_m, g.ball_y_m
        mm = float(_match_min(np.array([g.time_s]), np.array([half]), H)[0])
        out.append(dict(minute=int(mm) + 1, team=scorer, video_s=round(float(g.time_s), 1), half=half,
                        shot_x=round(float(sx), 1), shot_y=round(float(sy), 1), goal_side="right" if right else "left",
                        clues_agree=bool(by_ko == scorer), confirmed=False))
        log(f"possible goal: {NAME[scorer]} {int(mm) + 1}' (video {g.time_s / 60:.1f} min)")
    return out


def _half(t, H):
    """0 = not play (before kick-off, half-time break, after the end), 1 or 2."""
    h1e = H.get("h1_end", H["k2"])
    return np.where(t < H["k1"], 0, np.where(t < h1e, 1, np.where(t < H["k2"], 0, np.where(t <= H["end"], 2, 0))))


def _attack_right(team, half, H):
    """True where `team` attacks the right-hand goal in that half."""
    left1 = H["h1_left"]
    defends_left = np.where(half == 1, team == left1, team != left1)
    return defends_left


def _match_min(t, half, H):
    return np.where(half == 1, (t - H["k1"]) / 60, np.where(half == 2, 45 + (t - H["k2"]) / 60, np.nan))


def run(res, H=None, log=print, names=None, colours=None):
    """names/colours: {'A': 'Inter Lagos', 'B': ...} and {'A': '#1d2b53', ...}; saved to teams.json for re-runs."""
    res = Path(res)
    tj = res / "teams.json"
    if names or colours:
        old = json.loads(tj.read_text()) if tj.exists() else {}
        tj.write_text(json.dumps(dict(names=names or old.get("names"), colours=colours or old.get("colours")), indent=1))
    T = json.loads(tj.read_text()) if tj.exists() else {}
    global NAME, COL
    NAME = T.get("names") or {"A": "Team A", "B": "Team B"}
    COL = T.get("colours") or {"A": "#2f6fdf", "B": "#e0602f"}
    pos = pd.read_csv(res / "positions.csv")
    ps = pd.read_csv(res / "possession.csv")
    ex = pd.read_csv(res / "extras.csv") if (res / "extras.csv").exists() else pd.DataFrame(columns=["t", "cls"])
    if len(ex) and "frame" in ex and len(pos) > 1:  # time from the frame number: older runs wrote t at the wrong fps
        q = pos[pos.frame > 0]
        fps = float(np.median(q.frame / q.time_s))
        ex["t"] = ex.frame / fps
    # drop frames whose pitch mapping is squashed (all players on one line, e.g. the halfway line)
    if (res / "pitch.csv").exists():
        pt = pd.read_csv(res / "pitch.csv")
        w, h = 1280, 720
        if (res / "tracks.csv").exists():
            tk = pd.read_csv(res / "tracks.csv", usecols=["x2", "y2"])
            w, h = (1920, 1080) if tk.x2.max() > 1300 else (1280, 720)
        hm = pt[[f"h{i}" for i in range(9)]].values.reshape(-1, 3, 3)
        bad = set(pt.frame[[not view_ok(m, w, h) for m in hm]])
        # also frames where everyone lands on one line although the camera shows several players
        spread = pos.groupby("frame").agg(n=("x_m", "size"), sx=("x_m", "std"), sy=("y_m", "std"))
        bad |= set(spread.index[(spread.n >= 6) & ((spread.sx < 1.5) | (spread.sy < 1.0))])
        pos = pos[~pos.frame.isin(bad)]
        ps.loc[ps.frame.isin(bad), ["ball_x_m", "ball_y_m"]] = np.nan
        log(f"pitch: {len(bad)} frames with a squashed view dropped ({len(bad) / max(1, len(pt)) * 100:.0f}%)")
    off = ~(ps.ball_x_m.between(-3, L + 3) & ps.ball_y_m.between(-3, W + 3))
    ps.loc[off, ["ball_x_m", "ball_y_m"]] = np.nan
    if H is None:
        H = soft_restarts(pos, ps, find_halves(pos, ex, log), log)
    (res / "halves.json").write_text(json.dumps(H, indent=1))

    # ---- goalkeepers: in the file their team came from one side vote for the whole match; redo per half ----
    pos["half"] = _half(pos.time_s.values, H)
    gk = (pos.role == "goalkeeper") & (pos.half > 0)
    left_team = np.where(pos.half == 1, H["h1_left"], "B" if H["h1_left"] == "A" else "A")
    right_team = np.where(left_team == "A", "B", "A")
    gk_med = pos[gk].groupby("track_id").x_m.median()
    side = pos.track_id.map(gk_med)
    pos.loc[gk, "team"] = np.where(side[gk] < L / 2, left_team[gk], right_team[gk])
    pos = pos[pos.half > 0].copy()

    # ---- possession, territory, field tilt ----
    ps["half"] = _half(ps.time_s.values, H)
    ps = ps[(ps.half > 0) & ps.team_in_possession.isin(["A", "B"])].copy()
    ps["min"] = _match_min(ps.time_s.values, ps.half.values, H)
    tm = ps.team_in_possession.values
    ar = _attack_right(tm, ps.half.values, H)
    bx = ps.ball_x_m.values
    ps["adv_x"] = np.where(ar, bx, L - bx)  # ball x in the attacking direction of the team in possession
    ps["final3"] = ps.adv_x > 2 * L / 3  # NaN ball -> False
    dt = float(np.median(np.diff(ps.time_s.values)))

    def team_block(d):
        out = {}
        for t in ("A", "B"):
            m = d.team_in_possession == t
            out[t] = dict(poss=m.mean() * 100, final3=(m & d.final3).sum())
        f3 = out["A"]["final3"] + out["B"]["final3"]
        for t in ("A", "B"):
            out[t]["tilt"] = out[t]["final3"] / f3 * 100 if f3 else np.nan
        return out

    stats = []
    for name, d in (("match", ps), ("1st half", ps[ps.half == 1]), ("2nd half", ps[ps.half == 2])):
        b = team_block(d)
        for t in ("A", "B"):
            stats.append(dict(period=name, team=t, possession_pct=round(b[t]["poss"], 1),
                              field_tilt_pct=round(b[t]["tilt"], 1),
                              final_third_possession_s=round(b[t]["final3"] * dt)))
    st = pd.DataFrame(stats)

    # ---- running distance per team (only what the camera saw) ----
    pos = pos.sort_values(["track_id", "time_s"])
    seen = pos[pos.team.isin(["A", "B"]) & pos.x_m.between(-2, L + 2) & pos.y_m.between(-2, W + 2)]
    dtp = seen.groupby("track_id").time_s.diff()
    step = (seen.speed_mps * dtp).where(dtp < 1.0, 0).fillna(0)
    dist = step.groupby([seen.half, seen.team]).sum() / 1000
    st["distance_seen_km"] = [round(dist.get((1, r.team), 0) + dist.get((2, r.team), 0), 1) if r.period == "match"
                              else round(dist.get((1 if r.period == "1st half" else 2, r.team), 0), 1)
                              for r in st.itertuples()]
    st.to_csv(res / "team_stats.csv", index=False)

    # ---- timeline in 5-minute blocks of match time ----
    ps["blk"] = (np.clip(ps["min"], 0, 120) // 5 * 5).astype(int)
    ps.loc[(ps.half == 1) & (ps.blk >= 45), "blk"] = 45  # first-half stoppage time
    tl = []
    for (h, k), d in ps.groupby(["half", "blk"]):
        b = team_block(d)
        tl.append(dict(half=h, from_min=k, possession_A=round(b["A"]["poss"], 1),
                       tilt_A=round(b["A"]["tilt"], 1) if not np.isnan(b["A"]["tilt"]) else None))
    tl = pd.DataFrame(tl)
    tl.to_csv(res / "timeline.csv", index=False)

    goals = find_goals(ps, H, log)
    pd.DataFrame(goals).to_csv(res / "goals.csv", index=False)
    _report(res, pos, ps, st, tl, H, goals)
    lines = ["possible goals: " + (", ".join(f"{NAME[g['team']]} {g['minute']}'" for g in goals) or "none found"),
             f"halves (video min): KO {H['k1'] / 60:.1f}, 2H {H['k2'] / 60:.1f}, end {H['end'] / 60:.1f}; "
             f"{H['h1_left']} defends left in 1H",
             st.to_string(index=False), "timeline (A possession %, A field tilt %):",
             " ".join(f"{int(r.from_min)}{'+' if r.half == 1 and r.from_min == 45 else ''}'{r.possession_A:.0f}/{r.tilt_A if r.tilt_A is not None else '-'}" for r in tl.itertuples())]
    (res / "summary.txt").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    return st


def _cmap(hexcol):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("t", ["#ffffff", hexcol])


def _pitch(ax):
    import matplotlib.patches as mp
    kw = dict(color="#cfd8cf", lw=1)
    ax.add_patch(mp.Rectangle((0, 0), L, W, fill=False, **kw))
    ax.plot([L / 2, L / 2], [0, W], **kw)
    ax.add_patch(mp.Circle((L / 2, W / 2), 9.15, fill=False, **kw))
    for x0, s in ((0, 1), (L, -1)):
        ax.add_patch(mp.Rectangle((x0 if s > 0 else x0 - 16.5, W / 2 - 20.16), 16.5, 40.32, fill=False, **kw))
        ax.add_patch(mp.Rectangle((x0 if s > 0 else x0 - 5.5, W / 2 - 9.16), 5.5, 18.32, fill=False, **kw))
    ax.set_xlim(-2, L + 2); ax.set_ylim(W + 2, -2); ax.set_aspect("equal"); ax.axis("off")


def _report(res, pos, ps, st, tl, H, goals=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CA, CB = COL["A"], COL["B"]
    NA, NB = NAME["A"], NAME["B"]
    fig = plt.figure(figsize=(12, 13), facecolor="white")
    gs = fig.add_gridspec(4, 2, height_ratios=[0.5, 1, 1, 1.1], hspace=0.35, wspace=0.08)
    m = st[st.period == "match"].set_index("team")
    ax = fig.add_subplot(gs[0, :]); ax.axis("off")
    t1 = ax.text(0, 0.85, NA, fontsize=17, weight="bold", color=CA)
    fig.canvas.draw()
    t2 = ax.annotate("  v  ", xycoords=t1, xy=(1, 0), va="bottom", fontsize=17, weight="bold", color="#333")
    t3 = ax.annotate(NB, xycoords=t2, xy=(1, 0), va="bottom", fontsize=17, weight="bold", color=CB)
    ax.annotate("   Deep Scout match report", xycoords=t3, xy=(1, 0), va="bottom", fontsize=13, color="#555")
    row = [("Possession", "possession_pct", "%"), ("Field tilt", "field_tilt_pct", "%"),
           ("Final-third possession", "final_third_possession_s", " s"), ("Distance seen", "distance_seen_km", " km")]
    for i, (lab, col, u) in enumerate(row):
        x = i * 0.25
        ax.text(x, 0.45, lab, fontsize=10, color="#555")
        ax.text(x, 0.05, f"{m.loc['A', col]:g}{u}", fontsize=16, color=CA, weight="bold")
        ax.text(x + 0.11, 0.05, f"{m.loc['B', col]:g}{u}", fontsize=16, color=CB, weight="bold")
    # timeline
    ax = fig.add_subplot(gs[1, :])
    x = tl.from_min.values + 2.5 + np.where(tl.half == 2, 5, 0)  # 5-minute gap for half-time
    ax.bar(x - 1, tl.possession_A - 50, width=2, color=[CA if v >= 50 else CB for v in tl.possession_A], label="possession")
    ax.plot(x, tl.tilt_A.astype(float) - 50, "o-", color="#222", lw=1.5, ms=4, label="field tilt")
    ax.axhline(0, color="#999", lw=0.8); ax.axvline(50, color="#bbb", ls="--", lw=0.8)
    ticks = [0, 15, 30, 45, 50, 65, 80, 95]
    ax.set_xticks(ticks); ax.set_xticklabels(["0", "15", "30", "45+", "HT 45", "60", "75", "90"])
    ax.set_ylim(-50, 50); ax.set_yticks([-50, -25, 0, 25, 50]); ax.set_yticklabels([f"{NB} 100", "75", "50", "75", f"{NA} 100"])
    ax.set_xlabel("match minute"); ax.set_title("Who was on top: possession (bars) and field tilt (line), 5-minute blocks", fontsize=11, loc="left")
    for g in goals:
        gx = g["minute"] + (5 if g["half"] == 2 else 0)
        ax.axvline(gx, color=COL[g["team"]], lw=2, alpha=0.7)
        ax.text(gx + 0.5, 44 if g["team"] == "A" else -46, f"goal? {g['minute']}'", color=COL[g["team"]], fontsize=9, weight="bold")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    # heat maps, both teams attacking left -> right
    for j, t in enumerate(("A", "B")):
        ax = fig.add_subplot(gs[2, j])
        d = pos[(pos.team == t) & (pos.role == "player")]
        ar = _attack_right(np.full(len(d), t), d.half.values, H)
        xs = np.where(ar, d.x_m, L - d.x_m); ys = np.where(ar, d.y_m, W - d.y_m)
        h, _, _ = np.histogram2d(xs, ys, bins=[42, 27], range=[[0, L], [0, W]])
        ax.imshow(h.T, extent=[0, L, W, 0], cmap=_cmap(COL[t]), interpolation="gaussian", aspect="equal")
        _pitch(ax); ax.set_title(f"{NAME[t]} outfield positions (attacking →)", fontsize=11, loc="left")
    # ball heat map in A's attacking direction
    ax = fig.add_subplot(gs[3, 0])
    ar = _attack_right(np.full(len(ps), "A"), ps.half.values, H)
    bx = np.where(ar, ps.ball_x_m, L - ps.ball_x_m); by = np.where(ar, ps.ball_y_m, W - ps.ball_y_m)
    ok = ~np.isnan(bx)
    h, _, _ = np.histogram2d(bx[ok], by[ok], bins=[42, 27], range=[[0, L], [0, W]])
    ax.imshow(h.T, extent=[0, L, W, 0], cmap="Greens", interpolation="gaussian", aspect="equal")
    for g in goals:  # shown in A's attacking direction like the map
        ar1 = _attack_right(np.array(["A"]), np.array([g["half"]]), H)[0]
        gx, gy = (g["shot_x"], g["shot_y"]) if ar1 else (L - g["shot_x"], W - g["shot_y"])
        gx, gy = min(max(gx, 1.5), L - 1.5), min(max(gy, 1.5), W - 1.5)
        ax.plot(gx, gy, "*", ms=16, color=COL[g["team"]], mec="white", mew=1.2)
        ax.text(gx, gy - 3, f"{g['minute']}'", ha="center", fontsize=9, weight="bold", color=COL[g["team"]])
    _pitch(ax); ax.set_title(f"Ball location ({NA} →), ★ possible goal", fontsize=11, loc="left")
    # territory bars
    ax = fig.add_subplot(gs[3, 1])
    thirds = np.digitize(bx[ok], [L / 3, 2 * L / 3])
    sh = np.bincount(thirds, minlength=3) / ok.sum() * 100
    ax.barh([f"{NA} defensive third", "Middle third", f"{NA} attacking third"], sh, color=[CB, "#999", CA])
    for i, v in enumerate(sh):
        ax.text(v + 1, i, f"{v:.0f}%", va="center")
    ax.set_xlim(0, 100); ax.set_title("Where the ball was", fontsize=11, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 0.005, f"Distance counts only what the camera showed. {NA} = A, {NB} = B.",
             fontsize=8, color="#777")
    fig.savefig(res / "report.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--k1", type=float); ap.add_argument("--k2", type=float); ap.add_argument("--end", type=float)
    ap.add_argument("--h1-left", choices=["A", "B"])
    ap.add_argument("--names", help='e.g. "Inter Lagos,Sporting Lagos" (A first)')
    ap.add_argument("--colours", help='e.g. "#1d2b53,#e8b500" (A first)')
    a = ap.parse_args()
    nm = dict(zip("AB", a.names.split(","))) if a.names else None
    cl = dict(zip("AB", a.colours.split(","))) if a.colours else None
    H = None
    if None not in (a.k1, a.k2, a.end) and a.h1_left:  # 0 is a valid kick-off time
        H = dict(k1=a.k1 * 60, k2=a.k2 * 60, end=a.end * 60, h1_left=a.h1_left, restarts=[])
    run(a.results, H, names=nm, colours=cl)

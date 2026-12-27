"""Stage 3 (part 2): on-ball events from the possession file.

Who holds the ball, frame by frame (possession.csv), is cut into "spells": one player on the ball.
What happens between two spells is the event:
    same team, ball travelled      -> pass (completed)
    other team, ball travelled     -> pass (failed); the receiver gets an interception
    other team, ball barely moved  -> tackle / duel won by the new holder, with a guess at the kind
                                      (duel_kind: tackle, ground duel, aerial duel; see _duel_kind)
    ball heads fast into the goal mouth -> shot (goal if a centre restart follows)
    pass to a team-mate who was beyond the second-last opponent at the moment of the pass -> offside (see _offsides)
Each event carries a confidence (how much of the ball path was really seen) so the review tool
can show only the doubtful ones.

    python -m dsv.events RESULTS_FOLDER
Writes events.csv and player_events.csv (counts per track), and candidates.csv: every pair of spells
the rules looked at, with its measurements and what the rules decided ("rule"). The tagger's verdicts on
these candidates are what the event judge (models/event_judge.json, made by learn.py) learns from.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dsv import judge as _judge
from dsv import touches as _touches

L, W = 105.0, 68.0
GOAL_Y = (W / 2 - 3.66, W / 2 + 3.66)
MIN_SPELL = 0.3     # s on the ball to count as holding it (one-touch passes are short)
BALL_FREE = 7.0     # m/s: a ball moving faster than this is in flight, nobody holds it
SANDWICH = 1.0      # s: an opponent touch shorter than this inside one team's move is ignored
DUEL_KEEP = 1.0     # s the winner must keep the ball for a tackle / duel won
BOX_X, BOX_Y = 16.5, (W / 2 - 20.16, W / 2 + 20.16)
LONG_BALL = 15.0    # m: a ball that travelled this far in the air into a contest makes it an aerial duel (a guess:
                    # the video gives no ball height, only that it came a long way, fast)


def _duel_kind(prev, a):
    """tackle: the loser had the ball under control (0.8 s+); aerial duel: the ball arrived as a long ball;
    ground duel: a short, scrappy contest on the ground."""
    if prev is not None and np.isfinite(prev["x1"]) and np.isfinite(a["x0"]):
        d = float(np.hypot(a["x0"] - prev["x1"], a["y0"] - prev["y1"]))
        dt = max(a["t0"] - prev["t1"], 1e-3)
        if d >= LONG_BALL and d / dt >= 6 and a["t1"] - a["t0"] < 1.5:
            return "aerial duel"
    return "tackle" if a["t1"] - a["t0"] >= 0.8 else "ground duel"


def _spells(ps, hold_speed=None):
    """Runs of the same holder. Short gaps (ball out of reach for < 0.7 s) inside one player's run are joined."""
    t = ps.time_s.values
    # ball speed from a lightly smoothed path: a ball in flight (a pass, a shot) has no holder
    sx = ps.ball_x_m.interpolate(limit=3).rolling(5, center=True, min_periods=2).median().values
    sy = ps.ball_y_m.interpolate(limit=3).rolling(5, center=True, min_periods=2).median().values
    v = np.full(len(t), np.nan)
    v[2:-2] = np.hypot(sx[4:] - sx[:-4], sy[4:] - sy[:-4]) / np.maximum(t[4:] - t[:-4], 1e-3)
    h = ps.holder_track.fillna(-1).astype(int).values.copy()
    # a dribbler running fast moves the ball fast too: only call it "in flight" when the ball outruns the holder
    lim = np.full(len(t), BALL_FREE) if hold_speed is None else np.maximum(BALL_FREE, np.nan_to_num(hold_speed) + 3.0)
    h[v > lim] = -1
    bx, by = ps.ball_x_m.values, ps.ball_y_m.values
    team = ps.holder_team.fillna("").values
    rows = []
    i, n = 0, len(h)
    while i < n:
        if h[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and h[j + 1] == h[i]:
            j += 1
        rows.append(dict(track=int(h[i]), team=team[i], t0=t[i], t1=t[j], i0=i, i1=j))
        i = j + 1
    sp = pd.DataFrame(rows)
    if not len(sp):
        return sp
    out = [sp.iloc[0].to_dict()]
    for r in sp.iloc[1:].to_dict("records"):
        p = out[-1]
        if r["track"] == p["track"] and r["t0"] - p["t1"] < 0.7:
            p["t1"], p["i1"] = r["t1"], r["i1"]
        else:
            out.append(r)
    sp = pd.DataFrame(out)
    # very short spells are mostly a loose ball rolling past a player, not possession
    sp = sp[(sp.t1 - sp.t0) >= MIN_SPELL].reset_index(drop=True)
    # A - (short B touch) - A: the opponent only brushed the ball, the move goes on
    dur = (sp.t1 - sp.t0).values
    tm = sp.team.values
    drop = [i for i in range(1, len(sp) - 1) if tm[i] != tm[i - 1] and tm[i - 1] == tm[i + 1]
            and dur[i] < SANDWICH and sp.t0.iloc[i + 1] - sp.t1.iloc[i - 1] < 4]
    sp = sp.drop(sp.index[drop]).reset_index(drop=True)

    def pos(i0, i1, last):
        rng = range(i1, i0 - 1, -1) if last else range(i0, i1 + 1)
        for k in rng:
            if np.isfinite(bx[k]):
                return bx[k], by[k]
        return np.nan, np.nan

    sp[["x0", "y0"]] = [pos(a, b, False) for a, b in zip(sp.i0, sp.i1)]
    sp[["x1", "y1"]] = [pos(a, b, True) for a, b in zip(sp.i0, sp.i1)]
    return sp


def _attack_right(team, half, H):
    left1 = H["h1_left"]
    return (team == left1) if half == 1 else (team != left1)


def _goal_dist(x, y, right):
    gx = L if right else 0.0
    return float(np.hypot(gx - x, W / 2 - y))


def _in_box(x, y, right):
    return (x > L - BOX_X if right else x < BOX_X) and BOX_Y[0] < y < BOX_Y[1]


def _seen_frac(ps_seen, i0, i1):
    s = ps_seen[i0:i1 + 1]
    return float(s.mean()) if len(s) else 0.0


def _features(cid, a, b, half, right, conf, t, bx, by, life):
    """What the judge sees about one pair of spells (a then b). Positions are turned so the
    team on the ball in spell a always attacks to the right (x = 105 is the goal they attack)."""
    def fl(x):
        return float(x) if x is not None and np.isfinite(x) else np.nan
    flip = (lambda x: x) if right else (lambda x: L - x)
    ax, ay, bx0, by0 = fl(a["x1"]), fl(a["y1"]), fl(b["x0"]), fl(b["y0"])
    seg = slice(a["i1"], b["i0"] + 1)
    sx, sy, st = bx[seg], by[seg], t[seg]
    ok = np.isfinite(sx) & np.isfinite(sy)
    vmax = travel = np.nan
    if ok.sum() >= 2:
        dx, dy, dt = np.diff(sx[ok]), np.diff(sy[ok]), np.maximum(np.diff(st[ok]), 1e-3)
        sp = np.hypot(dx, dy) / dt
        vmax, travel = float(np.nanmax(sp)) if len(sp) else np.nan, float(np.nansum(np.hypot(dx, dy)))
    la, lb = life.get(a["track"]), life.get(b["track"])
    d = float(np.hypot(bx0 - ax, by0 - ay)) if np.isfinite(ax) and np.isfinite(bx0) else np.nan
    return dict(cid=cid, t=round(float(a["t1"]), 2), half=half, team=a["team"], track=int(a["track"]),
                to_team=b["team"], to_track=int(b["track"]), t_b=round(float(b["t0"]), 2),
                same=int(a["team"] == b["team"]), same_track=int(a["track"] == b["track"]),
                gap=round(float(b["t0"] - a["t1"]), 2), dur_a=round(float(a["t1"] - a["t0"]), 2),
                dur_b=round(float(b["t1"] - b["t0"]), 2), dist=round(d, 2) if np.isfinite(d) else np.nan,
                seen=conf, ball_vmax=round(vmax, 2) if np.isfinite(vmax) else np.nan,
                ball_travel=round(travel, 2) if np.isfinite(travel) else np.nan,
                ax=round(flip(ax), 1) if np.isfinite(ax) else np.nan, ay=round(ay, 1) if np.isfinite(ay) else np.nan,
                bx=round(flip(bx0), 1) if np.isfinite(bx0) else np.nan, by=round(by0, 1) if np.isfinite(by0) else np.nan,
                goal_d_a=round(_goal_dist(ax, ay, right), 1) if np.isfinite(ax) else np.nan,
                goal_d_b=round(_goal_dist(bx0, by0, right), 1) if np.isfinite(bx0) else np.nan,
                a_on_line=int(np.isfinite(ay) and min(abs(ay), abs(ay - W)) <= 1.5),
                new_track=int(bool(la and lb and abs(lb[0] - la[1]) < 1.5)),
                w_a=int(a.get("w", 2)), w_b=int(b.get("w", 2)), i_a=int(a["i1"]), i_b=int(b["i0"]),
                shot_rule=0, rule="",
                # raw positions (not features): used if the judge adds an event the rules missed
                rx0=fl(a["x1"]), ry0=fl(a["y1"]), rx1=fl(b["x0"]), ry1=fl(b["y0"]))


OFF_MARGIN = 1.0    # m: the receiver must be this far beyond the line (tracking and pitch-mapping error is about a metre)
MIN_DEF = 6         # opponents that must be visible at the moment of the pass to judge the line at all


def _offsides(e, ps, pos, H, log=print):
    """Offside: a pass (not a throw-in or corner) to a team-mate who, at the moment the ball left the passer's foot, was in
    the opponents' half, ahead of the ball and more than OFF_MARGIN beyond the second-last opponent.
    From one broadcast camera this is a rough guess: the whole back line is often not in shot, the goalkeeper is usually
    off-screen (then the last visible outfield player stands in for the second-last), positions are mapped from the image
    with about a metre of error, and the pass moment is only known to a frame or two. Each one keeps how far beyond the
    line the receiver was (offside_m) and a confidence from that margin."""
    out = []
    if pos is None or not len(e):
        return out
    frames = np.unique(pos.frame.values)
    by_frame = {f: d for f, d in pos.groupby("frame")}
    pt, pf = ps.time_s.values, ps.frame.values
    for r in e[e.type.eq("pass") & e.to_track.notna()].itertuples():
        i = int(np.clip(np.searchsorted(pt, r.t), 0, len(pt) - 1))
        k = int(np.clip(np.searchsorted(frames, pf[i]), 0, len(frames) - 1))
        if abs(int(frames[k]) - int(pf[i])) > 15:
            continue
        d = by_frame[frames[k]]
        right = _attack_right(r.team, r.half, H)
        u = (lambda x: x) if right else (lambda x: L - x)
        rec = d[d.track_id == int(r.to_track)]
        opp = d[(d.team != r.team) & d.team.isin(["A", "B"]) & d.role.isin(["player", "goalkeeper"])]
        if not len(rec) or len(opp) < MIN_DEF:
            continue
        ur = u(float(rec.x_m.iloc[0]))
        uo = np.sort(u(opp.x_m.values.astype(float)))[::-1]
        has_gk = bool((opp.role == "goalkeeper").any())
        line = uo[1] if has_gk else uo[0]   # keeper not in shot: assume he is behind everyone, so the last visible
        ub = u(float(r.x0)) if np.isfinite(r.x0) else ur  # outfield player is the second-last opponent
        beyond = ur - max(line, ub, L / 2)
        if beyond <= OFF_MARGIN:
            continue
        conf = round(min(0.8, 0.35 + 0.08 * (beyond - OFF_MARGIN) + (0.1 if has_gk else 0)), 2)
        out.append(dict(t=r.t, half=r.half, type="offside", team=r.team, track=int(r.to_track), to_track=r.track,
                        x0=float(rec.x_m.iloc[0]), y0=float(rec.y_m.iloc[0]), x1=np.nan, y1=np.nan, outcome="",
                        progressive=False, into_box=False, dist_to_goal=None, conf=conf, cid=-1,
                        offside_m=round(float(beyond), 1), keeper_seen=has_gk))
    if out:
        log(f"offside: {len(out)} possible (rough: one camera rarely shows the whole back line)")
    return out


def detect(res, log=print, mode="touch"):
    """mode: "touch" (the ball's path shows who touched it) or "nearest" (the older rules, kept as a fallback)."""
    touch = mode == "touch"
    res = Path(res)
    ps = pd.read_csv(res / "possession.csv")
    H = json.loads((res / "halves.json").read_text())
    ball = pd.read_csv(res / "ball.csv")
    seen = ps.frame.map(dict(zip(ball.frame, ball.kind == "seen"))).fillna(False).values
    off = ~(ps.ball_x_m.between(-3, L + 3) & ps.ball_y_m.between(-3, W + 3))
    ps.loc[off, ["ball_x_m", "ball_y_m"]] = np.nan
    restarts = H.get("restarts", [])
    hs = None
    if not touch and (res / "positions.csv").exists():  # the holder's own running speed, to tell a fast dribble from a pass
        pos = pd.read_csv(res / "positions.csv", usecols=["frame", "track_id", "speed_mps"])
        step = int(np.median(np.diff(np.unique(pos.frame.values[:5000])))) or 1
        sp_map = dict(zip(zip(pos.frame.values, pos.track_id.values), pos.speed_mps.values))
        hs = np.array([sp_map.get((int(round(f / step) * step), int(tr)), np.nan) if np.isfinite(tr) else np.nan
                       for f, tr in zip(ps.frame.values, ps.holder_track.values)])
    life = {}
    if (res / "tracklets.csv").exists():  # when each track starts and ends: a new track right where an old one
        tl = pd.read_csv(res / "tracklets.csv")  # stopped is the same player, not a pass
        life = {int(r.track_id): (r.first_s, r.last_s) for r in tl.itertuples()}
    if touch:
        sp = _touches.spells(ps, pd.read_csv(res / "positions.csv", usecols=["frame", "track_id", "team", "x_m", "y_m"]), seen)
    else:
        sp = _spells(ps, hs)
        sp["w"] = 2
    sp_all = sp  # every spell, for finding the shot of a goal (the dead time below must not hide it)
    gpath = res / "goals.csv"
    goals = pd.read_csv(gpath) if gpath.exists() and gpath.stat().st_size > 5 else pd.DataFrame()
    # after a goal until the kick-off: celebrations and replays, not play. It starts 3 s after the goal itself when
    # the goal is known (a quick restart can come 40 s after the goal, so a fixed 55 s used to hide the shot)
    gt = sorted(goals.video_s.tolist()) if len(goals) and "video_s" in goals else []
    dead = [(max([g + 3 for g in gt if r - 150 < g < r], default=r - 40), r) for r in restarts]
    sp = sp[np.array([not any(a <= t0 <= b for a, b in dead) for t0 in sp.t0], bool)].reset_index(drop=True)
    t, bx, by = ps.time_s.values, ps.ball_x_m.values, ps.ball_y_m.values
    ev = []
    cands = []
    nxt_team = dict(zip(sp.i0.values, sp.team.shift(-1).values))  # who has it after each spell
    prev_t1 = dict(zip(sp.i0.values, sp.t1.shift(1).fillna(-99).values))  # when the spell before it ended
    same_next = lambda a, b: a["team"] == b["team"]
    R = sp.to_dict("records")
    for ia, (a, b) in enumerate(zip(R, R[1:])):
        prev = R[ia - 1] if ia > 0 else None
        half = 1 if a["t1"] < H["k2"] else 2
        if a["t1"] < H["k1"] or a["t1"] > H.get("end", 1e9) or H.get("h1_end", H["k2"]) <= a["t1"] < H["k2"]:
            continue  # before kick-off, half-time break, after the end
        right = _attack_right(a["team"], half, H)
        gap = b["t0"] - a["t1"]
        conf = round(_seen_frac(seen, a["i1"], b["i0"]), 2)
        f = _features(len(cands), a, b, half, right, conf, t, bx, by, life)
        cands.append(f)
        # --- shot: between the two spells the ball reaches the goal mouth the holder attacks, fast ---
        gx = L if right else 0.0
        seg = slice(a["i1"], min(b["i0"], a["i1"] + 60) + 1)
        sx, sy, st = bx[seg], by[seg], t[seg]
        ok = np.isfinite(sx)
        shot = False
        if ok.sum() >= 2 and np.isfinite(a["x1"]):
            near = ok & (np.abs(sx - gx) < 3.0) & (np.abs(sy - W / 2) < 10)
            if near.any():
                k = np.flatnonzero(near)[0]
                d = np.hypot(sx[k] - a["x1"], sy[k] - a["y1"])
                dt = max(st[k] - st[0], 1e-3)
                xa_ = a["x1"] if right else L - a["x1"]  # distance along the pitch, attacking right
                on_byline = xa_ > L - 3 and abs(a["y1"] - W / 2) > 9
                outside = not (0 <= a["x1"] <= L and 0 <= a["y1"] <= W)
                if (d > 6 and d / dt > 8 and _goal_dist(a["x1"], a["y1"], right) < 30
                        and not on_byline and not outside):
                    shot = True
        if touch and a["team"] in ("A", "B"):
            shot = _touches.shot_like(a, b, t, bx, by, right) is not None and not (same_next(a, b) and gap < 0.9)
        f["shot_rule"] = int(shot)
        if shot:
            f["rule"] = "shot"
            goal = any(0 < r - a["t1"] < 150 for r in restarts) and not any(
                e["type"] == "shot" and e["outcome"] == "goal" and any(0 < r - e["t"] < 150 for r in restarts) for e in ev)
            ev.append(dict(t=round(a["t1"], 2), half=half, type="shot", team=a["team"], track=a["track"],
                           to_track=None, x0=a["x1"], y0=a["y1"], x1=gx, y1=W / 2,
                           outcome="goal" if goal else ("saved/blocked" if b["team"] != a["team"] else "off target/recovered"),
                           progressive=False, into_box=False, dist_to_goal=round(_goal_dist(a["x1"], a["y1"], right), 1),
                           conf=conf, cid=f["cid"]))
            if b["team"] != a["team"] and gap < 4:
                ev.append(dict(t=round(b["t0"], 2), half=half, type="save/block", team=b["team"], track=b["track"],
                               to_track=None, x0=b["x0"], y0=b["y0"], x1=b["x0"], y1=b["y0"], outcome="",
                               progressive=False, into_box=False, dist_to_goal=None, conf=conf, cid=f["cid"]))
            continue
        if gap > 5 or not (np.isfinite(a["x1"]) and np.isfinite(b["x0"])):
            f["rule"] = "x:lost"
            continue  # ball lost from view or out of play: no event
        d = float(np.hypot(b["x0"] - a["x1"], b["y0"] - a["y1"]))
        same = a["team"] == b["team"]
        kept = b["w"] >= 2 or nxt_team.get(b["i0"]) == b["team"]  # he, or a team-mate next, really had it
        if not same and d >= (2 if touch else 3) and ((not kept) if touch else (b["t1"] - b["t0"] < DUEL_KEEP or d < 5)):
            f["rule"] = "x:brief_touch"
            continue  # a touch by an opponent who did not keep it: not a clear turnover
        if same and a["track"] == b["track"]:
            f["rule"] = "x:same_track"
            continue
        if same and (d < 2 if touch else (d < 3 and gap < 0.8)):
            f["rule"] = "x:tiny_layoff"
            continue  # the same player picked up by a new track, or a tiny lay-off: not counted
        la, lb = life.get(a["track"]), life.get(b["track"])
        if same and la and lb and abs(lb[0] - la[1]) < 1.5 and d < 8 and lb[0] >= la[1] - 0.5:
            f["rule"] = "x:new_track"
            continue  # the tracker lost the player and started a new track on him
        if not same and d < (2 if touch else 3):
            kind = _duel_kind(prev, a)
            f["duel_kind"] = kind
            if touch:
                scrappy = not kept or gap > 1.0
            else:
                scrappy = b["t1"] - b["t0"] < DUEL_KEEP or gap > 1.2 or (kind == "tackle" and gap > 0.6)
            if scrappy:
                f["rule"] = "x:fifty_fifty"
                continue  # a 50-50 that nobody really won
            ev.append(dict(t=round(b["t0"], 2), half=half, type="tackle/duel won", team=b["team"], track=b["track"],
                           to_track=a["track"], x0=b["x0"], y0=b["y0"], x1=b["x0"], y1=b["y0"], outcome="won",
                           progressive=False, into_box=False, dist_to_goal=None,
                           conf=conf if kind == "tackle" else round(conf * 0.8, 2), cid=f["cid"], duel_kind=kind))
            f["rule"] = "duel"
            continue
        d0, d1 = _goal_dist(a["x1"], a["y1"], right), _goal_dist(b["x0"], b["y0"], right)
        own40 = (a["x1"] < 0.4 * L) if right else (a["x1"] > 0.6 * L)
        prog = same and not own40 and (d0 - d1 >= 10 or (_in_box(b["x0"], b["y0"], right) and not _in_box(a["x1"], a["y1"], right)))
        on_line = min(abs(a["y0"]), abs(a["y0"] - W)) <= 1.5 and min(abs(a["y1"]), abs(a["y1"] - W)) <= 1.5
        throw = on_line and a["t1"] - a["t0"] >= 0.8 and 2 < a["x0"] < L - 2
        if touch:
            dead_ball = a["t0"] - prev_t1.get(a["i0"], -99) > 2.5
            edge_y, edge_x = min(abs(a["y0"]), abs(a["y0"] - W)), min(abs(a["x0"]), abs(a["x0"] - L))
            throw = dead_ball and edge_y <= 2.5 and edge_x > 2.5
        corner = (a["x0"] < 2 or a["x0"] > L - 2) and (a["y0"] < 2 or a["y0"] > W - 2)
        if touch:
            corner = dead_ball and edge_x <= 3 and edge_y <= 3
        if (min(abs(a["y1"]), abs(a["y1"] - W)) <= 1.5 or a["y1"] < 0 or a["y1"] > W) and not throw and not corner:
            # a ball parked outside the touchline (spare ball, ball boy) is not a pass
            if a["y0"] < -1.5 or a["y0"] > W + 1.5:
                f["rule"] = "x:parked_ball"
                continue
        f["rule"] = "pass"
        ev.append(dict(t=round(a["t1"], 2), half=half, type="throw-in" if throw else ("corner" if corner else "pass"), team=a["team"], track=a["track"], to_track=b["track"],
                       x0=a["x1"], y0=a["y1"], x1=b["x0"], y1=b["y0"], outcome="complete" if same else "intercepted",
                       progressive=bool(prog), into_box=bool(same and _in_box(b["x0"], b["y0"], right)),
                       dist_to_goal=round(d0, 1), conf=conf, cid=f["cid"]))
        if not same:
            ev.append(dict(t=round(b["t0"], 2), half=half, type="interception" if gap < 1.2 else "recovery", team=b["team"], track=b["track"],
                           to_track=a["track"], x0=b["x0"], y0=b["y0"], x1=b["x0"], y1=b["y0"], outcome="",
                           progressive=False, into_box=False, dist_to_goal=None, conf=conf, cid=f["cid"]))
    # the learned judge (if trained) can veto a rule's event or add one the rules missed
    cdf = pd.DataFrame(cands)
    ev = _judge.apply(ev, cdf, log=log)
    cdf.to_csv(res / "candidates.csv", index=False)
    # carries: a spell in which the holder moves the ball 10 m+ towards goal (progressive carry)
    for a in sp.to_dict("records"):
        if not (np.isfinite(a["x0"]) and np.isfinite(a["x1"])) or a["t1"] - a["t0"] < 0.8:
            continue
        if a["t0"] < H["k1"] or a["t0"] > H.get("end", 1e9) or H.get("h1_end", H["k2"]) <= a["t0"] < H["k2"]:
            continue
        half = 1 if a["t0"] < H["k2"] else 2
        right = _attack_right(a["team"], half, H)
        gain = _goal_dist(a["x0"], a["y0"], right) - _goal_dist(a["x1"], a["y1"], right)
        if gain >= 10:
            ev.append(dict(t=round(a["t0"], 2), half=half, type="progressive carry", team=a["team"], track=a["track"],
                           to_track=None, x0=a["x0"], y0=a["y0"], x1=a["x1"], y1=a["y1"], outcome="",
                           progressive=True, into_box=bool(_in_box(a["x1"], a["y1"], right)),
                           dist_to_goal=None, conf=round(_seen_frac(seen, a["i0"], a["i1"]), 2), cid=-1))
    cols = ["t", "half", "type", "team", "track", "to_track", "x0", "y0", "x1", "y1", "outcome", "progressive",
            "into_box", "dist_to_goal", "conf", "cid"]
    e = pd.DataFrame(ev, columns=None if ev else cols).sort_values("t").reset_index(drop=True)  # no events: empty table
    e.loc[e.outcome == "goal", "outcome"] = "saved/blocked"
    if "duel_kind" not in e:
        e["duel_kind"] = None
    for g in goals.to_dict("records"):
        r = min((x for x in restarts if x > g["video_s"]), default=g["video_s"] + 60)
        right = _attack_right(g["team"], g["half"], H)
        # the moment the ball first reached that goal mouth: the shot is the last attacking spell before it
        gx = L if right else 0.0
        w = ps[ps.time_s.between(r - 150, r) & ((ps.ball_x_m - gx).abs() < 3) & ((ps.ball_y_m - W / 2).abs() < 6)]
        if len(w):  # several visits (a saved shot, then the goal): take the start of the last visit
            grp = (w.time_s.diff() > 10).cumsum()
            tg = float(w.time_s[grp == grp.iloc[-1]].iloc[0])
        else:
            tg = r - 10
        cand = sp_all[(sp_all.team == g["team"]) & (sp_all.t1 < tg) & (sp_all.t1 > r - 150)].copy()
        cand = cand[[np.isfinite(x) and _goal_dist(x, y, right) < 35 for x, y in zip(cand.x1, cand.y1)]]
        if not len(cand):  # no attacking spell seen near goal: still record the goal, on the goal-mouth moment
            e = pd.concat([e, pd.DataFrame([dict(t=round(tg, 2), half=g["half"], type="shot", team=g["team"], track=None,
                                                 to_track=None, x0=g.get("shot_x"), y0=g.get("shot_y"), x1=L if right else 0.0,
                                                 y1=W / 2, outcome="goal", progressive=False, into_box=False, dist_to_goal=None,
                                                 conf=0.3, cid=-1)])]).sort_values("t").reset_index(drop=True)
            log(f"goal at video {tg / 60:.1f} min recorded without a shooter: pick the player in the Tagger")
            continue
        a = cand.iloc[-1]
        prev = e[(e.type == "shot") & (e.team == g["team"]) & (e.t.between(a.t1 - 1, a.t1 + 3))]
        if len(prev):
            e.loc[prev.index[-1], "outcome"] = "goal"
        else:
            e = pd.concat([e, pd.DataFrame([dict(t=round(a.t1, 2), half=g["half"], type="shot", team=g["team"],
                                                 track=int(a.track), to_track=None, x0=a.x1, y0=a.y1,
                                                 x1=L if right else 0.0, y1=W / 2, outcome="goal", progressive=False,
                                                 into_box=False, dist_to_goal=round(_goal_dist(a.x1, a.y1, right), 1),
                                                 conf=0.5, cid=-1)])]).sort_values("t").reset_index(drop=True)
    # offside: needs every player's position at the moment of each pass
    if (res / "positions.csv").exists():
        P = pd.read_csv(res / "positions.csv", usecols=["frame", "track_id", "team", "role", "x_m", "y_m"])
        off = _offsides(e, ps, P, H, log=log)
        if off:
            e = pd.concat([e, pd.DataFrame(off)]).sort_values("t").reset_index(drop=True)
    # shot assists / assists: the completed pass that led straight to a shot by the receiver
    e["key_pass"] = False
    e["assist"] = False
    for i in e.index[e.type == "shot"]:
        prev = e[(e.index < i) & (e.type == "pass") & (e.t > e.at[i, "t"] - 8)]
        if len(prev) and prev.iloc[-1].outcome == "complete" and prev.iloc[-1].to_track == e.at[i, "track"]:
            j = prev.index[-1]
            e.at[j, "key_pass"] = True
            e.at[j, "assist"] = e.at[i, "outcome"] == "goal"
    for c in ("x0", "y0", "x1", "y1"):
        e[c] = e[c].astype(float).round(1)
    e.to_csv(res / "events.csv", index=False)

    # per-track counts (the tagging tool joins tracks into players)
    if not e.track.notna().any():  # nothing happened (a stoppage, a very short clip): an empty table, not a crash
        pd.DataFrame(columns=["track_id", "team"]).to_csv(res / "player_events.csv", index=False)
        log("events: none found")
        return e
    g = e.groupby("track")
    pe = pd.DataFrame(dict(
        team=g.team.first(),
        passes=g.apply(lambda d: (d.type == "pass").sum()),
        passes_complete=g.apply(lambda d: ((d.type == "pass") & (d.outcome == "complete")).sum()),
        progressive_passes=g.apply(lambda d: ((d.type == "pass") & d.progressive).sum()),
        passes_into_box=g.apply(lambda d: ((d.type == "pass") & d.into_box).sum()),
        key_passes=g.apply(lambda d: d.key_pass.sum()),
        assists=g.apply(lambda d: d.assist.sum()),
        progressive_carries=g.apply(lambda d: (d.type == "progressive carry").sum()),
        shots=g.apply(lambda d: (d.type == "shot").sum()),
        goals=g.apply(lambda d: ((d.type == "shot") & (d.outcome == "goal")).sum()),
        tackles_won=g.apply(lambda d: (d.type == "tackle/duel won").sum()),
        aerial_duels_won=g.apply(lambda d: ((d.type == "tackle/duel won") & (d.duel_kind == "aerial duel")).sum()),
        ground_duels_won=g.apply(lambda d: ((d.type == "tackle/duel won") & (d.duel_kind == "ground duel")).sum()),
        interceptions=g.apply(lambda d: (d.type == "interception").sum()),
        offsides=g.apply(lambda d: (d.type == "offside").sum()),
        saves_blocks=g.apply(lambda d: (d.type == "save/block").sum()),
    ))
    pe.index.name = "track_id"
    pe.to_csv(res / "player_events.csv")
    tm = e.groupby(["team", "type"]).size().unstack(fill_value=0)
    log(tm.to_string())
    return e


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--mode", choices=["touch", "nearest"], default="touch")
    a = ap.parse_args()
    detect(a.results, mode=a.mode)

"""The event verifier: a second opinion on every event, before it counts.

The event rules say WHAT happened. This module asks, for every pair of touches they looked at (also the ones
they threw away): how likely is it that this really was a pass / a lost ball, and that BOTH players are right?
It uses evidence the rules do not use: how sharply the ball changed course at each end, whether it flew
straight towards the receiver, how close the rivals were, how much of the ball's path was really seen, whether
the moves before and after fit, and how long-lived the two tracks are.

models/verifier.json holds the weights (engine/tests/train_verifier.py: Metrica open data game 1 with our own
kinds of errors added, checked on game 2). Your tagger verdicts still train judge.py on top.

Adds to events.csv:   conf (chance the event is real), conf_players (chance both players are right),
                      status (confirmed / check / rejected), why (short reasons when not confirmed)
Writes:               events_rejected.csv (kept out of the stats), missed.csv (likely events the rules threw away),
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import touches

MODEL = Path(__file__).resolve().parent.parent / "models" / "verifier.json"
L, W = 105.0, 68.0
OK, REJECT, MISSED = 0.80, 0.30, 0.60
FEATS = ["same", "gap", "dist", "seen", "speed", "straight", "aim", "kink_a", "kink_b", "da", "db", "opp_a", "opp_b",
         "crowd", "dur_a", "dur_b", "w_a", "w_b", "prev_same", "next_same", "next_team_b", "life_a", "life_b", "edge",
         "goal_d_a", "vb_in"]
CAP = dict(gap=6, dist=50, speed=30, straight=3, kink_a=20, kink_b=20, da=3, db=3, opp_a=8, opp_b=8, dur_a=5, dur_b=5,
           w_a=8, w_b=8, life_a=60, life_b=60, edge=15, goal_d_a=60, vb_in=30)


def features(c, ps, pos, life):
    """c: candidates.csv rows (one per pair of touches). Returns a DataFrame with FEATS."""
    t, x, y = ps.time_s.values, ps.ball_x_m.values, ps.ball_y_m.values
    near, dist, per = touches.nearest(ps, pos)
    k, vb, va = touches.kinks(t, x, y)
    n = len(t)
    ia, ib = c.i_a.values.astype(int), c.i_b.values.astype(int)
    around = lambda v, i, f: np.array([f(v[max(0, j - 1):min(n, j + 2)]) for j in i])
    opp = {"A": per["B"], "B": per["A"]}
    f = pd.DataFrame(index=c.index)
    f["same"] = c.same.values
    f["gap"], f["seen"] = c.gap.values, c.seen.values
    f["dist"] = c.dist.fillna(0).values
    f["speed"] = f.dist / np.maximum(f.gap, 0.08)
    f["straight"] = np.where(f.dist > 0.5, c.ball_travel.fillna(0).values / np.maximum(f.dist, 0.5), 3)
    dx, dy = c.rx1.values - c.rx0.values, c.ry1.values - c.ry0.values
    out = va[np.minimum(ia + 1, n - 1)]
    f["aim"] = np.nan_to_num((out[:, 0] * dx + out[:, 1] * dy) / np.maximum(np.hypot(*out.T) * np.hypot(dx, dy), 1e-6))
    f["kink_a"], f["kink_b"] = around(k, ia, np.max), around(k, ib, np.max)
    f["da"], f["db"] = around(dist, ia, np.min), around(dist, ib, np.min)
    f["opp_a"] = [opp[tm][i] if tm in opp else 8 for tm, i in zip(c.team, ia)]
    f["opp_b"] = [opp[tm][i] if tm in opp else 8 for tm, i in zip(c.to_team, ib)]
    f["crowd"] = ((f.opp_a < 1.5).astype(int) + (f.opp_b < 1.5).astype(int))
    f["dur_a"], f["dur_b"], f["w_a"], f["w_b"] = c.dur_a.values, c.dur_b.values, c.w_a.values, c.w_b.values
    tm, to = c.team.values, c.to_team.values
    f["prev_same"] = np.r_[0.5, (tm[:-1] == tm[1:]).astype(float)] if len(c) else []
    f["next_same"] = np.r_[(to[1:] == tm[:-1]).astype(float), 0.5] if len(c) else []
    f["next_team_b"] = np.r_[(to[1:] == to[:-1]).astype(float), 0.5] if len(c) else []
    ln = lambda tr: np.array([life[i][1] - life[i][0] if i in life else 0.0 for i in tr])
    f["life_a"], f["life_b"] = ln(c.track.values), ln(c.to_track.values)
    f["edge"] = np.minimum(np.minimum(c.ry0.abs(), (W - c.ry0).abs()), np.minimum(c.ry1.abs(), (W - c.ry1).abs())).values
    f["goal_d_a"] = c.goal_d_a.values
    f["vb_in"] = np.hypot(*vb[ib].T)
    f = f.replace([np.inf, -np.inf], np.nan)
    for q, hi in CAP.items():
        f[q] = f[q].fillna(hi if q in ("da", "db", "opp_a", "opp_b") else 0).clip(-hi, hi)
    return f[FEATS].fillna(0).astype(float)


def expand(F):
    """Each measurement, its square, and both again for same-team pairs only (passes and turnovers differ)."""
    X = F.values
    s = X[:, :1]
    Z = np.hstack([X, X[:, 1:] ** 2 / np.maximum(np.array([CAP.get(q, 1) for q in FEATS[1:]]), 1)])
    return np.hstack([Z, Z[:, 1:] * s])


def proba(m, F):
    Z = (expand(F) - np.array(m["mu"])) / np.array(m["sd"])
    Z = np.clip(Z, -6, 6)
    s = lambda q: 1 / (1 + np.exp(-(Z @ np.array(m[q]["w"]) + m[q]["b"])))
    return s("event"), s("players")


def _why(r):
    w = []
    if r.seen < 0.6: w.append("ball hidden for part of it")
    if r.crowd >= 1: w.append("rival right next to the ball")
    if r.kink_a < 3 and r.w_a < 2: w.append("no clear kick")
    if r.kink_b < 3 and r.w_b < 2: w.append("no clear receiving touch")
    if r.aim < 0.7 and r.dist > 5: w.append("ball did not head to the receiver")
    if min(r.life_a, r.life_b) < 3: w.append("player only tracked briefly")
    if r.gap > 3: w.append("long gap between touches")
    return "; ".join(w[:3]) or "weak evidence overall"


def run(res, log=print):
    res = Path(res)
    if not MODEL.exists() or not (res / "candidates.csv").exists():
        log("verifier: no model or no candidates, events left as they are")
        return None
    m = json.loads(MODEL.read_text())
    e, c = pd.read_csv(res / "events.csv"), pd.read_csv(res / "candidates.csv")
    if not len(e) or "w_a" not in c:
        return None
    ps = pd.read_csv(res / "possession.csv")
    pos = pd.read_csv(res / "positions.csv", usecols=["frame", "track_id", "team", "x_m", "y_m"])
    tl = pd.read_csv(res / "tracklets.csv")
    life = {int(r.track_id): (r.first_s, r.last_s) for r in tl.itertuples()}
    F = features(c, ps, pos, life)
    pe, pp = proba(m, F)
    c["p_real"], c["p_players"] = pe.round(3), np.minimum(pe, pp).round(3)
    c.to_csv(res / "candidates.csv", index=False)
    by = c.set_index("cid")
    e["ball_seen"] = e.conf
    e["conf_players"], e["status"], e["why"] = np.nan, "check", ""
    whys = dict(zip(c.cid, (_why(r) for r in F.itertuples())))
    # passes and everything that follows from them carry the verifier's answer. Shots, duels and carries are
    # too few in the open data to calibrate: shots and goals always go to a person, the rest keep "check"
    judged = e.type.isin(["pass", "throw-in", "corner", "interception", "recovery"]) & e.cid.isin(by.index)
    ids = e.cid[judged].astype(int)
    e.loc[judged, "conf"] = by.p_real.reindex(ids).values
    e.loc[judged, "conf_players"] = by.p_players.reindex(ids).values
    e.loc[judged, "status"] = np.where(e.conf[judged] >= OK, "confirmed", np.where(e.conf[judged] < REJECT, "rejected", "check"))
    e.loc[judged & (e.status != "confirmed"), "why"] = [whys[i] for i in e.cid[judged & (e.status != "confirmed")].astype(int)]
    e.loc[~judged & (e.type == "shot"), "why"] = "shots are always checked by you"
    # physically impossible: nobody passes faster than ~38 m/s, nothing happens far outside the pitch
    bad = ((e.x0 < -4) | (e.x0 > L + 4) | (e.y0 < -4) | (e.y0 > W + 4)) & (e.type != "shot")
    e.loc[bad, ["status", "why"]] = ["rejected", "outside the pitch"]
    # the same event twice
    dup = e.duplicated(["type", "team", "track", "t"], keep="first")
    e.loc[dup, ["status", "why"]] = ["rejected", "duplicate"]
    rej = e.status == "rejected"
    e[rej].to_csv(res / "events_rejected.csv", index=False)
    e = e[~rej].reset_index(drop=True)
    e.to_csv(res / "events.csv", index=False)
    miss = c[c.rule.astype(str).str.startswith("x:") & (c.p_real >= MISSED) & (c.same_track == 0)]
    miss.sort_values("p_real", ascending=False).to_csv(res / "missed.csv", index=False)
    n = e.status.value_counts()
    log(f"verifier: {n.get('confirmed', 0)} events confirmed, {n.get('check', 0)} to check, {int(rej.sum())} rejected, "
        f"{len(miss)} possible missed events")
    return e


if __name__ == "__main__":
    import sys
    run(sys.argv[1])

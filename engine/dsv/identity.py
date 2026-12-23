"""Player identity: turn thousands of broken track pieces into a short list of players.

Every track end is matched with every later track start of the same team AT ONCE (not one by one), by how far
the player would have had to run and by his place in the team's shape. Pass 1 makes "chains" (sure: ~98% of the
time under the right man in tests). Passes 2-3 work on those chains, whose place in the shape is known better,
and bridge longer gaps: these are "players" (probable: ~85-90%). The tagger shows players and lets you take a
wrong chain out; one name covers the whole player.

Writes identity.csv: track_id, chain, player, team, link_conf (how clear the link into this piece was).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

OVERLAP = 0.3   # s
# passes over the match: (longest gap in s, cost of leaving an end unlinked, how much worse the runner-up must be,
# weight of the place in the team's shape). Later passes work on the longer chains, whose place is known better.
PASSES = [(12.0, 9.0, 0.0, 0.35), (30.0, 9.0, 0.0, 1.0), (90.0, 10.0, 0.0, 1.5)]


def shape_places(pos, H=None):
    """Each player's place relative to his team's centre, per frame, attacking to the right."""
    p = pos[pos.team.isin(["A", "B"]) & (pos.role == "player")]
    g = p.groupby(["frame", "team"])
    n = g.x_m.transform("size")
    p = p.assign(rx=p.x_m - g.x_m.transform("median"), ry=p.y_m - g.y_m.transform("median"))[n >= 7]
    if H:
        half1 = p.time_s < H["k2"]
        right = np.where(half1, p.team == H["h1_left"], p.team != H["h1_left"])
        s = np.where(right, 1, -1)
        p = p.assign(rx=p.rx * s, ry=p.ry * s)
    return p


def _ends(pos):
    out = {}
    for tid, g in pos.sort_values("time_s").groupby("track_id"):
        t, x, y = g.time_s.values, g.x_m.values, g.y_m.values
        def vel(k):
            tt, xx, yy = t[k], x[k], y[k]
            d = tt[-1] - tt[0]
            return ((xx[-1] - xx[0]) / d, (yy[-1] - yy[0]) / d) if d > 0.3 else (0.0, 0.0)
        out[tid] = dict(t0=t[0], t1=t[-1], x0=x[0], y0=y[0], x1=x[-1], y1=y[-1], v1=vel(slice(-6, None)), v0=vel(slice(0, 6)),
                        team=g.team.iloc[0], role=g.role.iloc[0], n=len(g))
    return out


def link(pos, H=None, passes=None):
    """All passes. Returns {track: chain}, {track: confidence of the link into it}, ends, shape places."""
    sp0 = shape_places(pos, H)
    E0 = _ends(pos[pos.team.isin(["A", "B"])])
    chain, conf = {t: t for t in E0}, {}
    for p in passes or PASSES:
        q = pos[pos.track_id.isin(chain)].assign(track_id=lambda d: d.track_id.map(chain))
        c, cf = _link_once(q, sp0.assign(track_id=sp0.track_id.map(chain)), *p)
        first = {}
        for t in sorted(E0, key=lambda k: E0[k]["t0"]):
            first.setdefault(chain[t], t)
        conf.update({first[k]: v for k, v in cf.items()})
        chain = {t: c.get(k, k) for t, k in chain.items()}
    return chain, conf, E0, sp0


def _link_once(pos, sp, MAX_GAP, NO_LINK, MARGIN, SHAPE):
    E = _ends(pos[pos.team.isin(["A", "B"])])
    tail = sp.sort_values("time_s").groupby("track_id")
    slot = tail[["rx", "ry"]].mean()
    nx, conf = {}, {}
    for tm in ("A", "B"):
        ids = np.array([k for k, v in E.items() if v["team"] == tm])
        if len(ids) < 2:
            continue
        g = lambda q: np.array([E[i][q] for i in ids], float)
        t0, t1, x0, y0, x1, y1 = (g(q) for q in ("t0", "t1", "x0", "y0", "x1", "y1"))
        v1, v0 = np.array([E[i]["v1"] for i in ids]), np.array([E[i]["v0"] for i in ids])
        gk = np.array([E[i]["role"] == "goalkeeper" for i in ids])
        S = slot.reindex(ids).values
        order = np.argsort(t0)
        rows, cols, val = [], [], []
        for a in range(len(ids)):
            lo, hi = np.searchsorted(t0[order], [t1[a] - OVERLAP, t1[a] + MAX_GAP])
            js = order[lo:hi]
            js = js[(js != a) & (t1[js] > t1[a])]
            if not len(js):
                continue
            gap = np.maximum(t0[js] - t1[a], 0.1)
            m = np.minimum(gap, 0.8) / 2   # he keeps going a little, then anything can happen
            ex = x1[a] + v1[a, 0] * m - (x0[js] - v0[js, 0] * m)
            ey = y1[a] + v1[a, 1] * m - (y0[js] - v0[js, 1] * m)
            d = np.hypot(ex, ey)
            sig = 0.8 + 1.5 * gap ** 0.85
            c = 0.5 * (d / sig) ** 2 + 1.1 * np.log(sig / 0.8)
            sl = np.hypot(*(S[js] - S[a]).T)
            c = c + np.where(np.isfinite(sl), np.minimum(sl / 9.0, 3.0) ** 2 * SHAPE, 0.3)
            c = np.where((d > 9.0 * gap + 2.5) | (gk[js] != gk[a]), 99, c)
            for j, v in zip(js, c):
                if v < NO_LINK:
                    rows.append(a); cols.append(j); val.append(v)
        if not rows:
            continue
        n = len(ids)
        C = np.full((n, 2 * n), 1e3)
        C[rows, cols] = val
        C[np.arange(n), n + np.arange(n)] = NO_LINK
        r, k = linear_sum_assignment(C)
        for a, j in zip(r, k):
            if j >= n:
                continue
            row, col = np.delete(C[a, :n], j), np.delete(C[:, j], a)
            m = min(row.min(initial=1e3), col.min(initial=1e3), NO_LINK + 1.5) - C[a, j]
            if m >= MARGIN:
                nx[int(ids[a])] = int(ids[j])
                conf[int(ids[j])] = round(float(1 / (1 + np.exp(-(m - 0.5)))), 2)
    prv = {b: a for a, b in nx.items()}
    chain = {}
    for k in sorted(E, key=lambda q: E[q]["t0"]):
        if k in prv:
            continue
        cid = k
        while k is not None:
            chain[k] = cid
            k = nx.get(k)
    return chain, conf


def build(res, log=print):
    res = Path(res)
    pos = pd.read_csv(res / "positions.csv")
    H = json.loads((res / "halves.json").read_text()) if (res / "halves.json").exists() else None
    if not pos.team.isin(["A", "B"]).any():
        return {}, {}
    sure, conf, E, _ = link(pos, H, PASSES[:1])
    player, conf2, _, _ = link(pos, H)
    d = pd.DataFrame([dict(track_id=t, chain=sure[t], player=player[t], team=E[t]["team"],
                           link_conf=conf2.get(t, conf.get(t, 1.0))) for t in sure])
    d.to_csv(res / "identity.csv", index=False)
    log(f"identity: {len(sure)} track pieces -> {len(set(sure.values()))} sure chains -> {len(set(player.values()))} players-to-be")
    return sure, player


if __name__ == "__main__":
    import sys
    build(sys.argv[1])

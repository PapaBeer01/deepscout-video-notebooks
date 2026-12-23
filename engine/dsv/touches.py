"""Who TOUCHED the ball, instead of who is nearest to it.

A touch leaves a mark on the ball's path: it changes speed or direction next to a player. A player also has
the ball when it stays slow at his feet. Touches in a row by one player make a "spell"; events.py turns
pairs of spells into passes, interceptions, duels and shots.

Settings were tuned on Metrica open data game 1 and checked on game 2 (see engine/tests/bench.py).
"""
import numpy as np
import pandas as pd

KINK = 3.5      # m/s: change of the ball's velocity that counts as a touch
KINK_R = 1.5    # m: a player must be this close to the ball at that moment
HOLD_R = 1.0    # m: ball this close ...
HOLD_V = 7.0    # m/s: ... and slower than this = at his feet
HOLD_N = 3      # frames in a row
WIN = 2         # frames each side for the velocity before / after
JOIN_S = 4.0    # s: two touches by the same player this close in time are one spell
TEAM_SD = 0.8   # m: how far off a player's distance to the ball can be; two rivals closer than this are a toss-up
SWITCH = 2.5    # what a change of team costs when the ball is steady; less after a long gap, nothing in a clear win
GLANCE_S = 1.2  # s: an opponent's single contact inside a move that carries on this fast is ignored


def nearest(ps, pos, teams=("A", "B")):
    """Nearest team player to the ball at every possession.csv row, players interpolated between detections.
    Returns (track, distance, second-nearest OPPONENT distance)."""
    f = ps.frame.values
    bx, by = ps.ball_x_m.values, ps.ball_y_m.values
    n = len(f)
    d1, t1 = np.full(n, np.inf), np.full(n, -1)
    dt = {tm: np.full(n, np.inf) for tm in teams}
    q = pos[pos.team.isin(teams)].sort_values("frame")
    step = np.median(np.diff(np.unique(pos.frame.values[:20000]))) if len(pos) > 1 else 1
    for (tid, tm), g in q.groupby(["track_id", "team"], sort=False):
        gf = g.frame.values
        a, b = np.searchsorted(f, gf[0]), np.searchsorted(f, gf[-1], side="right")
        if b <= a:
            continue
        ff = f[a:b]
        d = np.hypot(np.interp(ff, gf, g.x_m.values) - bx[a:b], np.interp(ff, gf, g.y_m.values) - by[a:b])
        k = np.clip(np.searchsorted(gf, ff), 1, max(1, len(gf) - 1)) if len(gf) > 1 else np.zeros(len(ff), int)
        if len(gf) > 1:  # do not trust a long hole in the track
            d = np.where(gf[k] - gf[k - 1] > 6 * step, np.inf, d)
        d = np.where(np.isfinite(d), d, np.inf)
        w = d < d1[a:b]
        d1[a:b][w], t1[a:b][w] = d[w], tid
        dt[tm][a:b] = np.minimum(dt[tm][a:b], d)
    return t1, d1, dt


def near_per_team(ps, pos):
    """For each team: its nearest player to the ball at every row, and his distance."""
    out = {}
    for tm in ("A", "B"):
        n, d, _ = nearest(ps, pos[pos.team == tm], teams=(tm,))
        out[tm] = (n, d)
    return out


def team_path(hits, sd=None, switch=None):
    """The most likely team for every touch, looked at TOGETHER. hits: rows (time, dist A, dist B, weight).
    A marker standing next to the receiver is often a few centimetres nearer to the ball than the receiver; one
    touch alone can't tell them apart, but the touches before and after can. Returns 0 (A) / 1 (B) per touch."""
    sd, switch = sd or TEAM_SD, SWITCH if switch is None else switch
    n = len(hits)
    if not n:
        return np.zeros(0, int)
    t = np.array([h[0] for h in hits])
    D = np.minimum(np.array([[h[1], h[2]] for h in hits], float), 4.0)
    c = 0.5 * (D / sd) ** 2 * np.array([[min(h[3], 2)] for h in hits]) ** 0.5
    best, back = c[0].copy(), np.zeros((n, 2), int)
    for i in range(1, n):
        s = switch * np.exp(-max(0.0, t[i] - t[i - 1] - 1.0) / 3.0)
        stay, move = best, best[::-1] + s
        back[i] = np.where(move < stay, [1, 0], [0, 1])
        best = np.minimum(stay, move) + c[i]
    k = np.zeros(n, int)
    k[-1] = int(np.argmin(best))
    for i in range(n - 1, 0, -1):
        k[i - 1] = back[i, k[i]]
    return k


def kinks(t, x, y, win=WIN):
    """Size of the ball's velocity change at each frame, and its speed just before / after."""
    s = lambda v: pd.Series(v).rolling(3, center=True, min_periods=1).mean().where(np.isfinite(v)).values
    X, Y, n = s(x), s(y), len(t)
    vb = np.full((n, 2), np.nan)
    va = vb.copy()
    if n > win:
        vb[win:] = np.c_[X[win:] - X[:-win], Y[win:] - Y[:-win]] / np.maximum(t[win:] - t[:-win], 1e-3)[:, None]
        va[:-win] = vb[win:]
    return np.nan_to_num(np.hypot(*(va - vb).T)), vb, va


def spells(ps, pos):
    """Spells like events._spells (track, team, t0, t1, i0, i1, x0, y0, x1, y1) plus w = strength of the contact:
    1 = a single change of the ball's path, 2+ = the ball was at his feet or he touched it more than once."""
    t, x, y = ps.time_s.values, ps.ball_x_m.values, ps.ball_y_m.values
    per = near_per_team(ps, pos)
    dA, dB = per["A"][1], per["B"][1]
    near = np.where(dA <= dB, per["A"][0], per["B"][0])
    dist = np.minimum(dA, dB)
    team = pos.groupby("track_id").team.first().to_dict()
    k, _, va = kinks(t, x, y)
    sp = np.hypot(*va.T)
    n = len(t)
    hits = []
    for i in np.flatnonzero((k >= KINK) & (k >= np.roll(k, 1)) & (k >= np.roll(k, -1))):
        j = min(range(max(0, i - 1), min(n, i + 2)), key=lambda q: dist[q])
        if dist[j] <= KINK_R:
            hits.append((i, j, 1))
    slow = (dist <= HOLD_R) & (np.nan_to_num(sp, nan=99) <= HOLD_V)
    run = 0
    for i in range(n):
        run = run + 1 if slow[i] and i and near[i] == near[i - 1] else int(slow[i])
        if run >= HOLD_N:
            hits.append((i, i, 2))
    hits.sort()
    who = team_path([(t[i], dA[j], dB[j], w) for i, j, w in hits])
    hits = [(i, per["AB"[k]][0][j], w) for (i, j, w), k in zip(hits, who) if per["AB"[k]][1][j] <= 2.5]
    S = []
    for i, p, w in hits:
        if S and S[-1]["track"] == p and t[i] - S[-1]["t1"] < JOIN_S:
            S[-1].update(i1=i, t1=t[i], w=S[-1]["w"] + w)
        else:
            S.append(dict(track=int(p), team=team[p], i0=i, i1=i, t0=t[i], t1=t[i], w=w))
    keep = []
    for q, s in enumerate(S):
        if 0 < q < len(S) - 1 and s["w"] <= 1:
            a, b = S[q - 1], S[q + 1]
            if a["team"] == b["team"] != s["team"] and b["t0"] - a["t1"] < GLANCE_S:
                continue
        keep.append(s)
    d = pd.DataFrame(keep, columns=["track", "team", "i0", "i1", "t0", "t1", "w"])
    for e, i in (("0", "i0"), ("1", "i1")):
        d["x" + e], d["y" + e] = x[d[i].values.astype(int)], y[d[i].values.astype(int)]
    return d


def shot_like(a, b, t, x, y, right, L=105.0, W=68.0, max_d=33.0, v_min=11.0, mouth=8.5):
    """After spell a's last touch, is the ball struck at the goal a attacks? Uses only the ball's path, so a
    blocked or saved shot that never reaches the line still counts. Returns the projected miss distance or None."""
    gx = L if right else 0.0
    x0, y0 = a["x1"], a["y1"]
    if not np.isfinite(x0) or np.hypot(gx - x0, W / 2 - y0) > max_d:
        return None
    if abs(gx - x0) < 3 and abs(y0 - W / 2) > 9:
        return None
    i0, i1 = int(a["i1"]), int(b["i0"])
    k = np.arange(i0, min(i1, i0 + 40) + 1)
    k = k[np.isfinite(x[k])]
    k = k[t[k] - t[i0] <= 0.65]
    if len(k) < 3:
        return None
    dx, dy, dt = x[k[-1]] - x0, y[k[-1]] - y0, t[k[-1]] - t[i0]
    if dt <= 0 or np.hypot(dx, dy) / dt < v_min or (dx > 0) != right or abs(dx) < 1.0:
        return None
    miss = abs(y0 + dy / dx * (gx - x0) - W / 2)
    return miss if miss < mouth else None

"""Physical stats from pitch positions: distance, speed zones, sprints, top speed (per track and per team).

    python -m dsv.physical RESULTS_FOLDER

Uses positions.csv (metres). Positions are smoothed over ~1 s first, because raw tracking jitter
would otherwise add phantom metres and fake sprints. Zones (m/s): walk < 2, jog 2-4, run 4-5.5,
high-speed running 5.5-7, sprint > 7 (25.2 km/h). A sprint counts when speed stays > 7 m/s for 1 s.
Writes physical_tracks.csv and physical_teams.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ZONES = [("walk", 0, 2), ("jog", 2, 4), ("run", 4, 5.5), ("hsr", 5.5, 7), ("sprint", 7, 99)]
SPRINT_MPS, SPRINT_MIN_S, MAX_MPS, GAP_S = 7.0, 1.0, 10.0, 1.0


def _smooth(g, win_s=1.0):
    dt = np.median(np.diff(g.time_s.values)) if len(g) > 1 else 0.2
    w = max(3, int(round(win_s / max(dt, 1e-3))) | 1)
    x = g.x_m.rolling(w, center=True, min_periods=1).median()
    y = g.y_m.rolling(w, center=True, min_periods=1).median()
    return x.rolling(w, center=True, min_periods=1).mean(), y.rolling(w, center=True, min_periods=1).mean()


def per_track(pos):
    rows = []
    pos = pos[pos.team.isin(["A", "B"]) & pos.role.isin(["player", "goalkeeper"])]
    for tid, g in pos.sort_values("time_s").groupby("track_id"):
        if len(g) < 5:
            continue
        x, y = _smooth(g)
        t = g.time_s.values
        dt = np.diff(t)
        step = np.hypot(np.diff(x.values), np.diff(y.values))
        v = np.where(dt > 0, step / np.maximum(dt, 1e-6), 0)
        ok = (dt < GAP_S) & (v < MAX_MPS)
        step, v, dt = step[ok], v[ok], dt[ok]
        r = dict(track_id=tid, team=g.team.iloc[0], role=g.role.mode()[0], seconds=round(float(dt.sum()), 1),
                 distance_m=round(float(step.sum()), 1),
                 top_speed_kmh=round(float(np.percentile(v, 99) * 3.6), 1) if len(v) else 0.0)
        for name, lo, hi in ZONES:
            r[f"{name}_m"] = round(float(step[(v >= lo) & (v < hi)].sum()), 1)
        # sprints: runs of > 7 m/s lasting >= 1 s
        fast = np.r_[False, v > SPRINT_MPS, False]
        edges = np.flatnonzero(np.diff(fast.astype(int)))
        n = 0
        for a, b in zip(edges[::2], edges[1::2]):
            if dt[a:b].sum() >= SPRINT_MIN_S:
                n += 1
        r["sprints"] = n
        r["m_per_min"] = round(r["distance_m"] / max(r["seconds"] / 60, 1e-6), 1) if r["seconds"] >= 30 else None
        rows.append(r)
    return pd.DataFrame(rows)


def per_team(tr):
    cols = ["seconds", "distance_m", "sprints"] + [f"{z}_m" for z, _, _ in ZONES]
    t = tr.groupby("team")[cols].sum().round(1)
    t["top_speed_kmh"] = tr.groupby("team").top_speed_kmh.max()
    t["hsr_plus_sprint_m"] = t.hsr_m + t.sprint_m
    return t.reset_index()


def run(res, log=print):
    res = Path(res)
    tr = per_track(pd.read_csv(res / "positions.csv"))
    tr.sort_values("distance_m", ascending=False).to_csv(res / "physical_tracks.csv", index=False)
    tm = per_team(tr)
    tm.to_csv(res / "physical_teams.csv", index=False)
    log(tm.to_string(index=False))
    return tr, tm


if __name__ == "__main__":
    run(sys.argv[1])

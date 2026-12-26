"""Stage 3 (part 3): value and creative stats on top of events.csv.

    python -m dsv.creative RESULTS_FOLDER

Adds to each event: xG (shots), xT added (completed passes and carries), pass direction / length class,
cross, cutback, switch, through ball, final-third and box entries, deep completion.
Then links actions to shots: key passes, assists, second assists, xA, shot- and goal-creating actions.
Pressures come from tracking: an opponent within 2.5 m of the ball holder, running in (3 m/s+) and closing.
Writes events.csv (enriched), pressures.csv, player_stats_tracks.csv (one row per track) and team_events.csv.

xG model: logistic regression on 7,354 non-penalty shots from StatsBomb open data (distance, angle,
opponents between ball and goal). xT: 16 x 12 expected-threat grid from the same data (Karun Singh's method).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

L, W = 105.0, 68.0
MODELS = Path(__file__).resolve().parent.parent / "models"
PRESS_R = 2.5     # m: opponent this close to the holder = a pressure
SCA_WINDOW = 8.0  # s before a shot in which the last two attacking actions count as shot-creating


def _load_models():
    xg = json.loads((MODELS / "xg_model.json").read_text())
    xt = json.loads((MODELS / "xt_grid.json").read_text())
    return xg, np.array(xt["grid"]), xt["nx"], xt["ny"]


def _to_att(x, y, right):
    """Coordinates with the team attacking towards x = L."""
    return (x, y) if right else (L - x, W - y)


def _xg(xg, x, y, opp):
    """x, y attacking right; opp: array of opponent positions (attacking frame)."""
    d = float(np.hypot(L - x, W / 2 - y))
    a1 = np.arctan2(W / 2 - 3.66 - y, L - x)
    a2 = np.arctan2(W / 2 + 3.66 - y, L - x)
    ang = abs(a2 - a1)
    n = 0
    if len(opp):
        P, A, B = np.array([x, y]), np.array([L, W / 2 - 3.66]), np.array([L, W / 2 + 3.66])
        v0, v1 = B - P, A - P
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        den = d00 * d11 - d01 * d01
        for q in opp:
            v2 = q - P
            d02, d12 = v0 @ v2, v1 @ v2
            u = (d11 * d02 - d01 * d12) / den
            v = (d00 * d12 - d01 * d02) / den
            n += int(u >= 0 and v >= 0 and u + v <= 1)
    f = dict(dist=d, logd=np.log(d + 0.5), angle=ang, n_block=n)
    z = xg["intercept"] + sum(c * f[k] for c, k in zip(xg["coef"], xg["cols"]))
    return float(1 / (1 + np.exp(-z)))


def run(res, log=print):
    res = Path(res)
    e = pd.read_csv(res / "events.csv")
    H = json.loads((res / "halves.json").read_text())
    pos = pd.read_csv(res / "positions.csv")
    xg, xt, NX, NY = _load_models()

    def right_of(team, half):
        return (team == H["h1_left"]) if half == 1 else (team != H["h1_left"])

    def xt_at(x, y):
        return xt[int(np.clip(x / L * NX, 0, NX - 1)), int(np.clip(y / W * NY, 0, NY - 1))]

    frames = np.sort(pos.frame.unique())
    times = pos.groupby("frame").time_s.first().reindex(frames).values
    byf = {f: g for f, g in pos.groupby("frame")}

    def players_at(t):
        i = int(np.clip(np.searchsorted(times, t), 0, len(frames) - 1))
        return byf[frames[i]]

    new = {k: [] for k in ("xg", "xt_added", "direction", "length", "cross", "cutback", "switch", "through_ball",
                           "final_third_entry", "box_entry", "deep_completion")}
    for r in e.itertuples():
        right = right_of(r.team, r.half)
        x0, y0 = _to_att(r.x0, r.y0, right)
        x1, y1 = _to_att(r.x1, r.y1, right)
        ok = np.isfinite([x0, y0, x1, y1]).all()
        is_pass = r.type in ("pass", "throw-in", "corner")
        done = is_pass and r.outcome == "complete"
        # xG
        if r.type == "shot" and np.isfinite(x0):
            g = players_at(r.t)
            opp = g[(g.team != r.team) & g.team.isin(["A", "B"])]
            ox, oy = _to_att(opp.x_m.values, opp.y_m.values, right)
            new["xg"].append(round(_xg(xg, x0, y0, np.c_[ox, oy]), 3))
        else:
            new["xg"].append(np.nan)
        # xT added by moving the ball (completed passes and carries)
        new["xt_added"].append(round(xt_at(x1, y1) - xt_at(x0, y0), 4) if ok and (done or r.type == "progressive carry") else np.nan)
        if is_pass and ok:
            dx, dy = x1 - x0, y1 - y0
            ang = np.degrees(np.arctan2(abs(dy), dx))
            new["direction"].append("forward" if ang < 45 else ("back" if ang > 135 else "sideways"))
            ln = np.hypot(dx, dy)
            new["length"].append("short" if ln < 15 else ("medium" if ln < 30 else "long"))
            in_box1 = x1 > L - 16.5 and abs(y1 - W / 2) < 20.16
            new["cross"].append(bool(x0 > 2 * L / 3 and abs(y0 - W / 2) > 20.16 and in_box1))
            new["cutback"].append(bool(x0 > L - 8 and abs(y0 - W / 2) < 25 and dx < 0 and in_box1))
            new["switch"].append(bool(abs(dy) > 30))
            # through ball: completed forward pass that ends behind the last opponent outfield player
            g = players_at(r.t)
            opp = g[(g.team != r.team) & (g.role == "player")]
            ox, _ = _to_att(opp.x_m.values, opp.y_m.values, right)
            last = np.sort(ox)[-1] if len(ox) else L
            new["through_ball"].append(bool(done and dx > 5 and x1 > last and x0 < last))
            new["final_third_entry"].append(bool(done and x0 < 2 * L / 3 <= x1))
            new["box_entry"].append(bool(done and in_box1 and not (x0 > L - 16.5 and abs(y0 - W / 2) < 20.16)))
            new["deep_completion"].append(bool(done and np.hypot(L - x1, W / 2 - y1) < 20))
        else:
            carry = r.type == "progressive carry" and ok
            new["direction"].append("")
            new["length"].append("")
            for k in ("cross", "cutback", "switch", "through_ball", "deep_completion"):
                new[k].append(False)
            new["final_third_entry"].append(bool(carry and x0 < 2 * L / 3 <= x1))
            new["box_entry"].append(bool(carry and x1 > L - 16.5 and abs(y1 - W / 2) < 20.16
                                         and not (x0 > L - 16.5 and abs(y0 - W / 2) < 20.16)))
    for k, v in new.items():
        e[k] = v

    # ---- link actions to shots: key pass / assist / second assist / xA / SCA / GCA ----
    for c in ("key_pass", "assist", "second_assist", "sca", "gca"):
        e[c] = False
    e["xa"] = 0.0
    att = e.type.isin(["pass", "throw-in", "progressive carry", "tackle/duel won", "interception"])
    for i in e.index[e.type == "shot"]:
        s = e.loc[i]
        before = e[(e.index < i) & att & (e.team == s.team) & (e.t > s.t - SCA_WINDOW)]
        # stop at a turnover: actions from an earlier spell of possession do not count
        lost = e[(e.index < i) & (e.t > s.t - SCA_WINDOW) & (e.team != s.team) & e.type.isin(["interception", "tackle/duel won"])]
        if len(lost):
            before = before[before.t > lost.t.max()]
        before = before.tail(2)
        for j in before.index:
            e.at[j, "sca"] = True
            e.at[j, "gca"] = bool(s.outcome == "goal")
        p = before[before.type.isin(["pass", "throw-in"]) & (before.outcome == "complete")]
        if len(p) and p.iloc[-1].to_track == s.track:
            j = p.index[-1]
            e.at[j, "key_pass"] = True
            e.at[j, "xa"] = float(s.xg) if np.isfinite(s.xg) else 0.0
            e.at[j, "assist"] = bool(s.outcome == "goal")
            if s.outcome == "goal" and len(p) > 1 and p.iloc[-2].to_track == p.iloc[-1].track:
                e.at[p.index[-2], "second_assist"] = True
    e.to_csv(res / "events.csv", index=False)

    # ---- pressures from tracking ----
    ps = pd.read_csv(res / "possession.csv")
    ps = ps[ps.holder_track.notna()]
    pr = []
    last, prev = {}, {}
    for r in ps.iloc[::3].itertuples():  # 5 checks a second
        g = players_at(r.time_s)
        h = g[g.track_id == r.holder_track]
        if not len(h):
            continue
        hx, hy = h.x_m.iloc[0], h.y_m.iloc[0]
        opp = g[(g.team != r.holder_team) & g.team.isin(["A", "B"])]
        d = np.hypot(opp.x_m - hx, opp.y_m - hy)
        for tid, dd, tm, spd in zip(opp.track_id, d, opp.team, opp.speed_mps):
            closing = dd < prev.get(tid, 99) - 0.3 and spd > 3.0  # moving in on the holder, not just standing near
            prev[tid] = dd
            if dd < PRESS_R and closing and r.time_s - last.get(tid, -9) > 2.0:  # one pressure per player per 2 s
                last[tid] = r.time_s
                pr.append(dict(t=round(r.time_s, 2), team=tm, track=int(tid), on_track=int(r.holder_track),
                               x=round(hx, 1), y=round(hy, 1)))
    pr = pd.DataFrame(pr, columns=["t", "team", "track", "on_track", "x", "y"])
    # successful pressure: the pressing team wins the ball within 5 s
    wins = e[e.type.isin(["interception", "tackle/duel won"])][["t", "team"]].values
    pr["won_ball_5s"] = np.array([bool(any((tm == wt) and (0 <= wt_t - t <= 5) for wt_t, wt in wins)) for t, tm in zip(pr.t, pr.team)], dtype=bool)  # dtype: also when there is no pressure at all
    pr.to_csv(res / "pressures.csv", index=False)

    # ---- per-track stats ----
    def cnt(mask):
        return e[mask].groupby("track").size()

    P = e.type.isin(["pass", "throw-in", "corner"])
    C = P & (e.outcome == "complete")
    S = e.type == "shot"
    st = pd.DataFrame(dict(
        passes=cnt(P), passes_complete=cnt(C),
        forward=cnt(P & (e.direction == "forward")), sideways=cnt(P & (e.direction == "sideways")),
        back=cnt(P & (e.direction == "back")),
        short=cnt(P & (e.length == "short")), medium=cnt(P & (e.length == "medium")), long=cnt(P & (e.length == "long")),
        progressive_passes=cnt(C & e.progressive), final_third_passes=cnt(C & e.final_third_entry),
        box_passes=cnt(C & e.box_entry), crosses=cnt(P & e.cross), cutbacks=cnt(P & e.cutback),
        switches=cnt(P & e.switch), through_balls=cnt(e.through_ball), deep_completions=cnt(e.deep_completion),
        key_passes=cnt(e.key_pass), assists=cnt(e.assist), second_assists=cnt(e.second_assist),
        sca=cnt(e.sca), gca=cnt(e.gca),
        progressive_carries=cnt(e.type == "progressive carry"),
        carries_final_third=cnt((e.type == "progressive carry") & e.final_third_entry),
        carries_box=cnt((e.type == "progressive carry") & e.box_entry),
        shots=cnt(S), goals=cnt(S & (e.outcome == "goal")),
        tackles_won=cnt(e.type == "tackle/duel won"), interceptions=cnt(e.type == "interception"),
        recoveries=cnt(e.type == "recovery"), throw_ins=cnt(e.type == "throw-in"), corners=cnt(e.type == "corner"),
        saves_blocks=cnt(e.type == "save/block"),
        pressures=pr.groupby("track").size(), pressures_won=pr[pr.won_ball_5s].groupby("track").size(),
    )).fillna(0).astype(int)
    st["xg"] = e[S].groupby("track").xg.sum().round(2)
    st["xa"] = e.groupby("track").xa.sum().round(2)
    st["xt_added"] = e.groupby("track").xt_added.sum().round(3)
    st = st.fillna(0)
    team = pd.concat([e.groupby("track").team.first(), pr.groupby("track").team.first()]).groupby(level=0).first()
    st.insert(0, "team", team.reindex(st.index))
    st.index.name = "track_id"
    st.to_csv(res / "player_stats_tracks.csv")
    tm = st.groupby("team").sum(numeric_only=True)
    # possession the way Opta / Sofascore count it: each team's share of the passes
    tot = tm.passes.sum()
    tm["possession_pass_share_pct"] = (tm.passes / tot * 100).round(1) if tot else 0
    tm.T.to_csv(res / "team_events.csv")
    log(tm.T.to_string())
    return e, st


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    run(ap.parse_args().results)

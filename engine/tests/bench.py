"""Test bench: feeds dsv.events / dsv.stage3 with Metrica open data (22 players + ball, github.com/metrica-sports/sample-data)
through a copy of stage2's possession loop, and adds our own kinds of errors (position, missing ball, wrong team, broken tracks)."""
import sys, json, tempfile, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dsv import events, stage3, judge
L, W = 105., 68.
POSS_DIST, POSS_CONFIRM, POSS_RELEASE_S, POSS_TEAM_S = 1.6, 2, 1.0, 0.8
D = Path(__import__("os").environ.get("METRICA", "metrica"))  # folder with g1_/g2_ RawEventsData and RawTrackingData CSVs

def load(g):
    out = {}
    for side, tm in (("Home", "A"), ("Away", "B")):
        p = D / f"g{g}_RawTrackingData_{side}_Team.csv"
        names = pd.read_csv(p, skiprows=2, nrows=0).columns
        d = pd.read_csv(p, skiprows=3, header=None)
        for c in range(3, d.shape[1] - 1, 2):
            n = str(names[c])
            x, y = d[c].values.astype(float) * L, d[c + 1].values.astype(float) * W
            if n.startswith("Ball"): out["ball"] = np.c_[x, y]
            else: out[(tm, int(n.replace("Player", "")))] = np.c_[x, y]
        out["t"], out["period"] = d[2].values.astype(float), d[0].values
    e = pd.read_csv(D / f"g{g}_RawEventsData.csv")
    e.columns = [c.strip() for c in e.columns]
    e["team"] = e.Team.map({"Home": "A", "Away": "B"})
    return out, e

def ar_noise(n, sd, tau, rng):   # slowly wandering error, like a mapping / foot-point error
    a = np.exp(-1 / tau); z = rng.normal(0, sd * np.sqrt(1 - a * a), n); o = np.empty(n); o[0] = rng.normal(0, sd)
    for i in range(1, n): o[i] = a * o[i - 1] + z[i]
    return o

def make(T, pos_sd=0, ball_sd=0, ball_miss=0, team_err=0, frag=0, poss_dist=POSS_DIST, confirm=POSS_CONFIRM, seed=0, bstep=2, hold=None):
    """returns positions, possession, ball, tracklets frames + truth map track->player"""
    rng = np.random.default_rng(seed)
    n = len(T["t"]); fr = np.arange(0, n, bstep); t = T["t"][fr]; dstep = 2 * bstep
    m = len(fr)
    cam = np.c_[ar_noise(m, pos_sd * .7, 25, rng), ar_noise(m, pos_sd * .7, 25, rng)] if pos_sd else np.zeros((m, 2))
    tr = {}; tid = 0; rows = []; tl = []; truth = {}
    for (tm, no), xy in ((k, v) for k, v in T.items() if isinstance(k, tuple)):
        p = xy[fr].copy()
        if pos_sd: p += cam + np.c_[ar_noise(m, pos_sd * .7, 6, rng), ar_noise(m, pos_sd * .7, 6, rng)]
        ok = np.isfinite(p[:, 0])
        if not ok.any(): continue
        # cut into tracks of random length (mean `frag` seconds), each may get the wrong team
        cuts = [0]
        while frag and cuts[-1] < m: cuts.append(cuts[-1] + max(8, int(rng.exponential(frag) * 25 / bstep)))
        if not frag: cuts = [0, m]
        gk = no in (11, 25)
        for a, b in zip(cuts, cuts[1:]):
            b = min(b, m); idx = np.arange(a, b)[ok[a:b]]
            if len(idx) < 10: continue
            tid += 1; tt = tm
            if team_err and not gk and rng.random() < team_err: tt = rng.choice(["other", "B" if tm == "A" else "A"])
            truth[tid] = (tm, no); tr[tid] = (tt, idx, p[idx])
            q = p[idx]; k = np.ones(5) / 5
            di = idx[(idx % 2) == 0]
            if len(di) < 3: continue
            qq = p[di]; xs = np.convolve(np.pad(qq[:, 0], 2, mode="edge"), k, "valid"); ys = np.convolve(np.pad(qq[:, 1], 2, mode="edge"), k, "valid")
            dt = np.diff(t[di]); sp = np.hypot(np.diff(xs), np.diff(ys)) / np.maximum(dt, 1e-6); sp[sp > 10] = np.nan; sp = np.r_[sp[:1], sp]
            rows.append(pd.DataFrame(dict(frame=fr[di], time_s=t[di].round(3), track_id=tid, team=tt, role="goalkeeper" if gk else "player", x_m=xs, y_m=ys, speed_mps=sp)))
            tl.append(dict(track_id=tid, team=tt, role="goalkeeper" if gk else "player", detections=len(di), first_s=t[idx[0]], last_s=t[idx[-1]]))
            tr[tid] = (tt, idx, np.c_[np.interp(idx, di, xs), np.interp(idx, di, ys)])
    pos = pd.concat(rows, ignore_index=True)
    b = T["ball"][fr].copy(); alive = np.isfinite(b[:, 0])
    if ball_sd or pos_sd: b += cam + rng.normal(0, max(ball_sd, 1e-9), b.shape)
    seen = alive.copy()
    if ball_miss:   # the ball disappears in bursts, more often when it is fast; gaps <= 6 frames bridged by a line
        i = 0
        target = ball_miss
        while i < m:
            if rng.random() < target / 5 : seen[i:i + max(1, int(rng.exponential(5)))] = False; i += 5
            i += 1
        x = np.where(seen, b[:, 0], np.nan); y = np.where(seen, b[:, 1], np.nan)
        x = pd.Series(x).interpolate(limit=6, limit_area="inside").values.copy(); y = pd.Series(y).interpolate(limit=6, limit_area="inside").values.copy()
        x[~alive] = np.nan; b = np.c_[x, y]
    team = {k: v[0] for k, v in tr.items()}
    dn = np.full(m, 1e9); nn = np.zeros(m, int)
    for k, (tt, idx, q) in tr.items():
        if tt not in "AB": continue
        dd = np.hypot(q[:, 0] - b[idx, 0], q[:, 1] - b[idx, 1]); dd[np.isnan(dd)] = 1e9
        w = dd < dn[idx]; dn[idx[w]] = dd[w]; nn[idx[w]] = k
    make.last = (tr, b, t, seen)
    # --- stage2.run possession loop, copied ---
    poss = []; holder, cand, cand_n, last_near_t, team_poss = None, None, 0, -1e9, None; team_cand = team_cand_t = None
    for i in range(m):
        f, tt = int(fr[i]), t[i]; bb = b[i] if np.isfinite(b[i, 0]) else None; near = int(nn[i]) if dn[i] <= poss_dist else None
        if near is not None:
            last_near_t = tt
            if near == holder: cand, cand_n = None, 0
            elif near == cand: cand_n += 1
            else: cand, cand_n = near, 1
            if cand is not None and (holder is None or cand_n >= confirm): holder, cand, cand_n = cand, None, 0
        elif tt - last_near_t > POSS_RELEASE_S: holder = None
        if holder is not None:
            ht = team[holder]
            if team_poss is None or ht == team_poss: team_poss, team_cand = ht, None
            elif team_cand != ht: team_cand, team_cand_t = ht, tt
            elif tt - team_cand_t >= POSS_TEAM_S: team_poss, team_cand = ht, None
        poss.append((f, round(tt, 3), holder if holder else np.nan, team[holder] if holder else np.nan, team_poss or np.nan,
                     np.nan if bb is None else round(bb[0], 2), np.nan if bb is None else round(bb[1], 2), dn[i] if near else np.nan))
    ps = pd.DataFrame(poss, columns=["frame", "time_s", "holder_track", "holder_team", "team_in_possession", "ball_x_m", "ball_y_m", "dist_m"])
    ball = pd.DataFrame(dict(frame=fr, kind=np.where(seen, "seen", "filled")))
    return pos, ps, ball, pd.DataFrame(tl), truth

def halves_true(T, e, restarts=()):
    k2 = float(T["t"][np.argmax(T["period"] == 2)]); x = T[("A", 11)][:200, 0]
    return dict(k1=0., h1_end=k2 - .1, k2=k2, end=float(T["t"][-1]), h1_left="A" if np.nanmean(x) < 52 else "B", restarts=list(restarts))

def run_events(pos, ps, ball, tl, H, mode="touch"):
    d = Path(tempfile.mkdtemp()); pos.to_csv(d / "positions.csv", index=False); ps.to_csv(d / "possession.csv", index=False)
    ball.to_csv(d / "ball.csv", index=False); tl.to_csv(d / "tracklets.csv", index=False); (d / "halves.json").write_text(json.dumps(H))
    with contextlib.redirect_stdout(io.StringIO()): ev = events.detect(d, log=lambda *a: None, mode=mode)
    return ev, pd.read_csv(d / "candidates.csv")

def match(pt, pteam, gt, gteam, tol):
    """one-to-one greedy matching in time, same team"""
    from scipy.optimize import linear_sum_assignment
    if not len(pt) or not len(gt): return 0, np.zeros(len(gt), bool)
    C = np.abs(np.subtract.outer(np.asarray(gt, float), np.asarray(pt, float))); C[np.not_equal.outer(np.asarray(gteam), np.asarray(pteam))] = 1e3
    C[C > tol] = 1e3; r, c = linear_sum_assignment(C); ok = C[r, c] < 1e3; hit = np.zeros(len(gt), bool); hit[r[ok]] = True
    return int(ok.sum()), hit

def score(ev, e, tol=1.2):
    gp = e[e.Type == "PASS"]; p = ev[ev.type.isin(["pass", "throw-in", "corner"]) & (ev.outcome == "complete")]
    n, hit = match(p.t, p.team, gp["Start Time [s]"], gp.team, tol)
    gs = e[e.Type == "SHOT"]; s = ev[ev.type == "shot"]; ns, _ = match(s.t, s.team, gs["Start Time [s]"], gs.team, 2.5)
    return dict(gt=len(gp), ours=len(p), hit=n, recall=n / len(gp), prec=n / max(1, len(p)), gt_shot=len(gs), our_shot=len(s), hit_shot=ns), hit

def full(ev, e):
    """recall / precision for every event class"""
    sub = e.Subtype.fillna(""); st = e["Start Time [s]"]; out = {}
    def one(name, gm, pm, tol):
        g, p = e[gm], ev[pm]; n, _ = match(p.t, p.team, g["Start Time [s]"], g.team, tol); out[name] = (len(g), len(p), n)
    P = ev.type.isin(["pass", "throw-in", "corner"])
    one("pass complete", e.Type == "PASS", P & (ev.outcome == "complete"), 1.2)
    one("pass lost", (e.Type == "BALL LOST") & ~sub.str.contains("THEFT"), P & (ev.outcome == "intercepted"), 1.5)
    one("ball won", e.Type == "RECOVERY", ev.type.isin(["interception", "recovery", "tackle/duel won"]), 1.5)
    one("shot", e.Type == "SHOT", ev.type == "shot", 2.0)
    one("throw-in", (e.Type == "SET PIECE") & (sub == "THROW IN"), ev.type == "throw-in", 3)
    one("corner", (e.Type == "SET PIECE") & (sub == "CORNER KICK"), ev.type == "corner", 3)
    return out

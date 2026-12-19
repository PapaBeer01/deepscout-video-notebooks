"""Checks that the scorer gives the right answer on made-up clips where the answer is known.

    cd engine
    python -m eval.test_eval            (add --trackeval PATH to also compare with the TrackEval library itself)

Each check builds a small fake match: 3 home players, 3 away, a referee and the ball, 20 s at 25 fps, where two
home players cross at 10 s. The "run" is then made perfect, or broken in one known way, and the scores must move
exactly as expected.
"""
import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from . import score as S

FPS, START, N, BSTEP, DSTEP = 25.0, 1000, 500, 2, 4
H_IMG2PITCH = np.diag([0.1, 0.1, 1.0])   # 10 px = 1 m, so pitch metres are easy to check


def people():
    """(gt id, label, x(t), y(t)) in pixels; home ids 1 and 2 cross at t = 10 s."""
    def lin(x0, y0, vx, vy):
        return lambda t: (x0 + vx * t, y0 + vy * t)
    return [(1, "home", lin(300, 300, 40, 0)), (2, "home", lin(1100, 300, -40, 0)), (3, "home", lin(300, 600, 10, 5)),
            (4, "away", lin(900, 500, -10, 0)), (5, "away", lin(1500, 400, 0, 10)), (6, "away", lin(1600, 700, -5, -5)),
            (7, "referee", lin(1000, 650, 5, 0))]


def build(tmp, mutate=None, drop=0.0, seed=0):
    rng = np.random.default_rng(seed)
    tmp = Path(tmp)
    gtd, res = tmp / "clips" / "c1", tmp / "res"
    (gtd / "gt").mkdir(parents=True)
    res.mkdir()
    labels = ["home", "away", "referee", "ball"]
    gt, tracks, frames, ball, pitch = [], [], [], [], []
    for k in range(N):
        vf, t = START + k, k / FPS
        for gid, lab, f in people():
            x, y = f(t)
            gt.append((k + 1, gid, x - 12, y - 60, 25, 60, 1, labels.index(lab) + 1, 1.0))
        bx, by = 500 + 30 * t, 450
        gt.append((k + 1, 99, bx - 3, by - 3, 6, 6, 1, 4, 1.0))
        if vf % BSTEP == 0:
            frames.append((vf, round(vf / FPS, 3), "wide", 1, 0))
            ball.append((vf, round(vf / FPS, 3), 1, bx, by, "seen"))
            pitch.append((vf, "anchor", 0.1, *H_IMG2PITCH.ravel()))
        if vf % DSTEP == 0:
            for gid, lab, f in people():
                if rng.random() < drop:
                    continue
                x, y = f(t)
                tid = mutate(gid, t) if mutate else gid + 100
                role = "referee" if lab == "referee" else "player"
                tracks.append((vf, round(vf / FPS, 3), 1, tid, x - 12, y - 60, x + 13, y, 0.9, role, "A" if lab == "home" else "B"))
    pd.DataFrame(gt).to_csv(gtd / "gt" / "gt.txt", header=False, index=False)
    (gtd / "gt" / "labels.txt").write_text("\n".join(labels) + "\n")
    pd.DataFrame([(i, n) for i, n in [(1, "Ade"), (2, "Bola"), (3, "Chidi"), (4, "Dayo"), (5, "Emeka"), (6, "Femi")]],
                 columns=["track_id", "name"]).to_csv(gtd / "players.csv", index=False)
    from dsv.pitch_template import POINTS
    lm = [(1 + 10 * j, p, POINTS[p][0] * 10, POINTS[p][1] * 10) for j in range(5) for p in (0, 5, 10, 16, 17)]
    pd.DataFrame(lm, columns=["frame", "point", "x", "y"]).to_csv(gtd / "landmarks.csv", index=False)
    pd.DataFrame(tracks, columns=["frame", "time_s", "segment", "track_id", "x1", "y1", "x2", "y2", "conf", "role", "team"]).to_csv(res / "tracks.csv", index=False)
    pd.DataFrame(frames, columns=["frame", "time_s", "shot", "segment", "cut"]).to_csv(res / "frames.csv", index=False)
    pd.DataFrame(ball, columns=["frame", "time_s", "segment", "x", "y", "kind"]).to_csv(res / "ball.csv", index=False)
    pd.DataFrame(pitch, columns=["frame", "source", "fit_error_m", *[f"h{i}" for i in range(9)]]).to_csv(res / "pitch.csv", index=False)
    pd.DataFrame([dict(clip_id="c1", match_id="m_test", camera="tactical", gt_dir="c1", start_frame=START, frame_base=1, split="test")]
                 ).to_csv(tmp / "clips" / "clips.csv", index=False)
    return tmp / "clips" / "clips.csv", res


def run(mutate=None, drop=0.0):
    with tempfile.TemporaryDirectory() as tmp:
        clips, res = build(tmp, mutate, drop)
        c = pd.read_csv(clips, dtype=str).iloc[0].to_dict()
        c["gt_dir"] = str(Path(clips).parent / c["gt_dir"])
        return S.score_clip(c, S.Results(res), log=lambda *a: None)


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {detail}")
    return bool(cond)


def tests():
    ok = True
    print("perfect run")
    r = run()
    ok &= check("IDF1 = 1", abs(r["IDF1"] - 1) < 1e-9, f"({r['IDF1']:.4f})")
    ok &= check("HOTA = 1", abs(r["HOTA"] - 1) < 1e-9, f"({r['HOTA']:.4f})")
    ok &= check("no switches, no breaks", r["IDSW"] == 0 and r["breaks_per_player_minute"] == 0)
    ok &= check("the crossing is found and kept", r["crossings_n"] == 1 and r["crossings_changed"] == 0, f"({r['crossings_n']}, {r['crossings_changed']})")
    ok &= check("referee left out (precision 1)", abs(r["det_precision"] - 1) < 1e-9)
    ok &= check("ball within 1 m everywhere", r["ball_within_1m"] == 1.0)
    ok &= check("pitch error 0", r["pitch_median_m"] < 1e-6 and r["pitch_mapped_share"] == 1.0, f"({r['pitch_median_m']})")

    print("two team-mates swap at the crossing")
    swap = lambda gid, t: {1: 102, 2: 101}.get(gid, gid + 100) if t > 10 else gid + 100
    r = run(swap)
    ok &= check("two identity switches", r["IDSW"] == 2, f"({r['IDSW']})")
    ok &= check("crossing marked swapped", r["crossings_swapped"] == 1 and r["crossing_switch_rate"] == 1.0)
    ok &= check("switch list says swap", all(s["kind"] == "swap" for s in r["switches"]) and len(r["switches"]) == 2)
    ok &= check("IDF1 drops to about 0.83", abs(r["IDF1"] - 5 / 6) < 0.03, f"({r['IDF1']:.3f})")

    print("one player's track breaks at 5 s")
    brk = lambda gid, t: 200 if (gid == 3 and t > 5) else gid + 100
    r = run(brk)
    ok &= check("one switch, a new track", r["IDSW"] == 1 and r["switches"][0]["kind"] == "new track")
    ok &= check("0.5 breaks per player-minute", abs(r["breaks_per_player_minute"] - 0.5) < 0.05, f"({r['breaks_per_player_minute']})")

    print("20% of detections missing")
    r = run(drop=0.2)
    ok &= check("recall about 0.8", abs(r["det_recall"] - 0.8) < 0.04, f"({r['det_recall']:.3f})")
    ok &= check("precision still 1", abs(r["det_precision"] - 1) < 1e-9)

    print("names")
    with tempfile.TemporaryDirectory() as tmp:
        clips, res = build(tmp)
        c = pd.read_csv(clips, dtype=str).iloc[0].to_dict()
        c["gt_dir"] = str(Path(clips).parent / c["gt_dir"])
        names = {101: "Ade", 102: "Chidi", 103: "", 104: "Dayo"}  # one wrong (102), one unnamed (103), 105/106 unnamed
        r = S.score_clip(c, S.Results(res), names, log=lambda *a: None)
        ok &= check("wrong-name rate 1/3", abs(r["wrong_name_rate"] - 1 / 3) < 0.01, f"({r['wrong_name_rate']})")
        ok &= check("named share 1/2", abs(r["named_share"] - 0.5) < 0.01, f"({r['named_share']})")

        print("held-out rule")
        (Path(S.HERE) / "training_matches.txt").read_text()
        orig = S.training_matches
        S.training_matches = lambda: {"m_test"}
        try:
            S.main(["--clips", str(clips), "--results", f"m_test={res}", "--out", str(Path(tmp) / "o")])
            ok &= check("refuses a test clip from a training match", False)
        except SystemExit as e:
            ok &= check("refuses a test clip from a training match", "training_matches" in str(e))
        finally:
            S.training_matches = orig
        S.main(["--clips", str(clips), "--results", f"m_test={res}", "--out", str(Path(tmp) / "o"), "--label", "test"])
        sheet = (Path(tmp) / "o" / "score_sheet.md").read_text()
        ok &= check("score sheet written with a pass mark", "IDF1" in sheet and "pass (>= 0.75)" in sheet)

    print("events")
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp)
        pd.DataFrame(dict(t=[10.0, 20.4, 31.0, 40.0], type=["pass", "pass", "shot", "pass"], team=["A", "B", "A", "A"], track=[1, 2, 3, 4])
                     ).to_csv(res / "events.csv", index=False)
        gtp = res / "gt_events.csv"
        pd.DataFrame(dict(time_s=[10.2, 20.0, 50.0, 31.5], type=["pass", "pass", "pass", "shot"], team=["home", "home", "away", "home"])
                     ).to_csv(gtp, index=False)
        e = S.score_events(gtp, S.Results(res), "home")
        ok &= check("pass precision 2/3, recall 2/3", e["pass"]["precision"] == 0.667 and e["pass"]["recall"] == 0.667, str(e["pass"]))
        ok &= check("team right 1/2 on passes", e["pass"]["team_right"] == 0.5)
        ok &= check("shot found", e["shot"]["recall"] == 1.0)
    return ok


def trackeval_compare(path, n=25):
    """Random sequences: our HOTA / IDF1 / MOTA must equal TrackEval's own code."""
    sys.path.insert(0, str(path))
    for a, b in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, a):
            setattr(np, a, b)
    from trackeval.metrics import HOTA, CLEAR, Identity
    rng = np.random.default_rng(1)
    ok = True
    for s in range(n):
        T, ng, nt = 30, rng.integers(2, 6), rng.integers(2, 8)
        seq = {"gt_ids": [], "tr_ids": [], "sim": []}
        for _ in range(T):
            g = np.sort(rng.choice(ng, rng.integers(0, ng + 1), replace=False))
            k = np.sort(rng.choice(nt, rng.integers(0, nt + 1), replace=False))
            seq["gt_ids"].append(g.astype(int))
            seq["tr_ids"].append(k.astype(int))
            sim = rng.random((len(g), len(k))) * (rng.random((len(g), len(k))) < 0.5)
            seq["sim"].append(sim)
        g_all = sorted({int(x) for a in seq["gt_ids"] for x in a})
        t_all = sorted({int(x) for a in seq["tr_ids"] for x in a})
        gm, tm = {v: i for i, v in enumerate(g_all)}, {v: i for i, v in enumerate(t_all)}
        data = dict(num_timesteps=T, num_gt_ids=len(g_all), num_tracker_ids=len(t_all),
                    num_gt_dets=sum(len(x) for x in seq["gt_ids"]), num_tracker_dets=sum(len(x) for x in seq["tr_ids"]),
                    gt_ids=[np.array([gm[int(x)] for x in a], int) for a in seq["gt_ids"]],
                    tracker_ids=[np.array([tm[int(x)] for x in a], int) for a in seq["tr_ids"]], similarity_scores=seq["sim"])
        ours = dict(gt_ids=data["gt_ids"], tr_ids=data["tracker_ids"], sim=seq["sim"])
        q = {"PRINT_CONFIG": False}
        h, c, i = HOTA(q).eval_sequence(data), CLEAR(q).eval_sequence(data), Identity(q).eval_sequence(data)
        mh, mc, mi = M.hota(ours), M.clear(ours), M.identity(ours)
        same = (abs(float(np.mean(h["HOTA"])) - mh["HOTA"]) < 1e-9 and abs(c["MOTA"] - mc["MOTA"]) < 1e-9 and c["IDSW"] == mc["IDSW"]
                and abs(i["IDF1"] - mi["IDF1"]) < 1e-9)
        if not same:
            print(f"  FAIL sequence {s}: TrackEval HOTA {np.mean(h['HOTA']):.6f} MOTA {c['MOTA']:.6f} IDSW {c['IDSW']} IDF1 {i['IDF1']:.6f} | "
                  f"ours {mh['HOTA']:.6f} {mc['MOTA']:.6f} {mc['IDSW']} {mi['IDF1']:.6f}")
            ok = False
    print(f"  {'ok  ' if ok else 'FAIL'} {n} random sequences match TrackEval (HOTA, MOTA, ID switches, IDF1)")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trackeval", default=None, help="folder holding TrackEval's 'trackeval' package, to compare against")
    a = ap.parse_args()
    ok = tests()
    if a.trackeval:
        print("TrackEval comparison")
        ok &= trackeval_compare(a.trackeval)
    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)

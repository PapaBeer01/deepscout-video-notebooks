"""Score a Deep Scout run against hand-checked clips.

    cd engine
    python -m eval.score --clips ../eval_data/clips.csv --results bra_fra=PATH/results.zip [--results ...]
                         [--names bra_fra=names.csv] [--events bra_fra=events_gt.csv --team-a bra_fra=home]
                         [--out score_sheet]

It reads the run's own files (tracks.csv, frames.csv, ball.csv, pitch.csv, events.csv) straight from results.zip
or an unzipped folder, compares them with the hand-checked clips described in clips.csv, and writes:
    score_sheet.md   the numbers, with the agreed pass marks next to them
    scores.json      the same, for comparing runs
    switches.csv     every identity switch: time, player, from track, to track, swap or new track
    crossings.csv    every time two team-mates crossed, and whether the tracker kept them apart
Nothing in the pipeline changes. See eval/README.md for how to make the clips.
"""
import argparse
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M

HERE = Path(__file__).resolve().parent

# Pass marks from the remediation plan (19 Dec 2026). Change them here once agreed; None = no mark yet.
PASS = {
    ("IDF1", "tactical"): 0.75, ("IDF1", "broadcast"): 0.65,
    ("crossing_switch_rate", None): 0.05,     # at most this share of crossings may end with a changed track
    ("ball_within_1m", "tactical"): 0.70,
    ("pitch_median_m", None): 1.0, ("pitch_p95_m", None): 2.5,
    ("wrong_name_rate", None): 0.02,
}


def pass_mark(metric, camera):
    return PASS.get((metric, camera), PASS.get((metric, None)))


# ---------------------------------------------------------------- reading files

class Results:
    """One run's files, from results.zip or a folder."""

    def __init__(self, path):
        self.path = Path(path)
        if self.path.is_file() and zipfile.is_zipfile(self.path):
            self.z = zipfile.ZipFile(self.path)
            self.names = self.z.namelist()
        else:
            self.z = None
            self.names = [str(p.relative_to(self.path)) for p in self.path.rglob("*") if p.is_file()]

    def has(self, name):
        return self._find(name) is not None

    def _find(self, name):
        hits = [n for n in self.names if n == name or n.endswith("/" + name)]
        return min(hits, key=len) if hits else None  # the top-level copy, not review_pack/...

    def csv(self, name, required=True):
        n = self._find(name)
        if n is None:
            if required:
                raise SystemExit(f"{self.path}: no {name} in the run's results")
            return None
        data = self.z.read(n) if self.z else (self.path / n).read_bytes()
        return pd.read_csv(io.BytesIO(data))


def load_gt(gt_dir):
    """CVAT 'MOT 1.1' export: gt/gt.txt (frame, id, x, y, w, h, outside/conf, class, visibility) + gt/labels.txt."""
    d = Path(gt_dir)
    g = d / "gt" if (d / "gt" / "gt.txt").exists() else d
    if not (g / "gt.txt").exists():
        raise SystemExit(f"{gt_dir}: no gt.txt (export the CVAT task as 'MOT 1.1' and unzip it here)")
    labels = [l.strip() for l in (g / "labels.txt").read_text().splitlines() if l.strip()] if (g / "labels.txt").exists() else []
    rows = pd.read_csv(g / "gt.txt", header=None).iloc[:, :9]
    rows.columns = ["frame", "id", "x", "y", "w", "h", "keep", "cls", "vis"][: rows.shape[1]]
    rows = rows[rows["keep"] != 0] if "keep" in rows else rows   # MOT 1.1: 0 = ignore / outside
    def label(c):
        c = int(c)
        return labels[c - 1].lower() if 1 <= c <= len(labels) else str(c)
    rows["label"] = rows["cls"].map(label)
    rows["kind"] = np.where(rows.label.str.contains("ball"), "ball",
                            np.where(rows.label.str.contains("ref") | rows.label.str.contains("official"), "referee", "player"))
    rows["team"] = np.where(rows.label.str.contains("home"), "home", np.where(rows.label.str.contains("away"), "away", ""))
    rows["x2"], rows["y2"] = rows.x + rows.w, rows.y + rows.h
    names = {}
    pf = d / "players.csv"
    if pf.exists():  # optional: CVAT track number -> real name (and team when the label doesn't say)
        for r in pd.read_csv(pf).itertuples():
            names[int(r.track_id)] = str(getattr(r, "name", "") or "")
    lm = pd.read_csv(d / "landmarks.csv") if (d / "landmarks.csv").exists() else None
    return rows, names, lm


# ---------------------------------------------------------------- one clip

def _dstep(tracks):
    f = np.unique(tracks.frame.values.astype(int))
    if len(f) < 3:
        return 1
    return int(np.gcd.reduce(np.diff(f)))


def score_clip(clip, res, pred_names=None, log=print):
    gt, gt_names, landmarks = load_gt(clip["gt_dir"])
    base, start = int(clip.get("frame_base", 1) or 1), int(clip["start_frame"])
    gt["vframe"] = gt.frame.astype(int) - base + start
    tracks, frames = res.csv("tracks.csv"), res.csv("frames.csv")
    fps = float(np.median(frames.frame / frames.time_s.replace(0, np.nan)))
    dstep = _dstep(tracks)
    analysed = frames.set_index("frame")
    det_frames = {int(f) for f in analysed.index if int(f) % dstep == 0}
    gt_frames = sorted(set(gt.vframe[gt.kind != "ball"]))
    ev_frames = [f for f in gt_frames if f in det_frames]
    if not ev_frames:
        raise SystemExit(f"clip {clip['clip_id']}: none of its frames were analysed by this run "
                         f"(clip covers video frames {gt_frames[0]}-{gt_frames[-1]}; check start_frame, or the run's START/END)")
    wide = {f for f in ev_frames if str(analysed.loc[f, "shot"]) == "wide"}
    scale = float(clip.get("pred_scale") or 0) or 1.0
    if scale == 1.0 and tracks.x2.max() <= 1281 and gt.x2.max() > 1300:
        scale = 1.5
        log(f"clip {clip['clip_id']}: run boxes look 1280 px wide, the clip 1920: scaling run boxes by 1.5")
    pred = tracks[tracks.role.astype(str) != "referee"].copy()
    for c in ("x1", "y1", "x2", "y2"):
        pred[c] = pred[c] * scale
    pby = {f: d for f, d in pred.groupby("frame")}
    gby = {f: d for f, d in gt[gt.kind == "player"].groupby("vframe")}
    rby = {f: d for f, d in gt[gt.kind == "referee"].groupby("vframe")}

    out = {"clip_id": clip["clip_id"], "match_id": clip["match_id"], "camera": clip["camera"], "split": clip.get("split", "test"),
           "frames_scored": len(ev_frames), "wide_share": round(len(wide) / len(ev_frames), 3), "dstep": dstep, "fps": round(fps, 3)}
    for subset, fl in (("all", ev_frames), ("wide", sorted(wide))):
        if not fl:
            continue
        seq, maps = _sequence(fl, gby, pby, rby)
        cl, idn, ho = M.clear(seq), M.identity(seq), M.hota(seq)
        key = "" if subset == "all" else "wide_"
        out.update({key + "det_precision": cl["Precision"], key + "det_recall": cl["Recall"], key + "MOTA": cl["MOTA"],
                    key + "IDF1": idn["IDF1"], key + "HOTA": ho["HOTA"], key + "DetA": ho["DetA"], key + "AssA": ho["AssA"],
                    key + "IDSW": cl["IDSW"], key + "_counts": {k: cl[k] for k in ("TP", "FN", "FP", "IDSW")} | {k: idn[k] for k in ("IDTP", "IDFN", "IDFP")}})
        if subset == "all":
            gt_inv, tr_inv = {v: k for k, v in maps[0].items()}, {v: k for k, v in maps[1].items()}
            sw = _switches(fl, cl["matches"], gt_inv, tr_inv, gt_names, fps)
            cr = _crossings(fl, gby, cl["matches"], maps[0], tr_inv, gt_names, fps)
            out["switches"], out["crossings"] = sw, cr
            out["crossings_n"] = len(cr)
            out["crossings_changed"] = sum(c["changed"] for c in cr)
            out["crossing_switch_rate"] = out["crossings_changed"] / len(cr) if cr else None
            out["crossings_swapped"] = sum(c["swapped"] for c in cr)
            out.update(_fragments(fl, cl["matches"], gt_inv, dstep, fps))
            if pred_names is not None:
                out.update(_names(cl["matches"], gt_inv, tr_inv, gt_names, pred_names))
    out.update(_ball(gt, res, scale))
    if landmarks is not None:
        out.update(_pitch(landmarks, base, start, res))
    return out


def _sequence(fl, gby, pby, rby):
    gmap, tmap = {}, {}
    seq = {"gt_ids": [], "tr_ids": [], "sim": []}
    for f in fl:
        g = gby.get(f, pd.DataFrame(columns=["id", "x", "y", "x2", "y2"]))
        p = pby.get(f, pd.DataFrame(columns=["track_id", "x1", "y1", "x2", "y2"]))
        gb, pb = g[["x", "y", "x2", "y2"]].values.astype(float), p[["x1", "y1", "x2", "y2"]].values.astype(float)
        r = rby.get(f)
        if r is not None and len(pb):  # a run box on a referee is neither right nor wrong: left out
            on_ref = M.iou(pb, r[["x", "y", "x2", "y2"]].values).max(1) >= 0.5
            on_pl = M.iou(pb, gb).max(1) >= 0.5 if len(gb) else np.zeros(len(pb), bool)
            keep = ~(on_ref & ~on_pl)
            p, pb = p[keep], pb[keep]
        gi = np.array([gmap.setdefault(int(i), len(gmap)) for i in g.id], int)
        ti = np.array([tmap.setdefault(int(i), len(tmap)) for i in p.track_id], int)
        seq["gt_ids"].append(gi)
        seq["tr_ids"].append(ti)
        seq["sim"].append(M.iou(gb, pb))
    return seq, (gmap, tmap)


def _switches(fl, matches, gt_inv, tr_inv, gt_names, fps):
    """Each time a player's matched track changes: to a brand-new track (a break) or to one another player had (a swap)."""
    last, owner, out = {}, {}, []
    for f, mm in zip(fl, matches):
        for g, t in mm:
            if g in last and last[g] != t:
                prev_owner = owner.get(t)
                out.append(dict(time_s=round(f / fps, 2), frame=f, player=gt_names.get(gt_inv[g]) or f"gt#{gt_inv[g]}",
                                from_track=tr_inv[last[g]], to_track=tr_inv[t],
                                kind="swap" if prev_owner is not None and prev_owner != g else "new track"))
            last[g] = t
            owner.setdefault(t, g)
    return out


def _crossings(fl, gby, matches, gmap, tr_inv, gt_names, fps, near=0.5, window_s=2.0):
    """Two team-mates whose feet come within half a body height of each other, both still there afterwards.
    For each, compare the run's track just before and just after: changed = a different track; swapped = each other's."""
    idx = {f: i for i, f in enumerate(fl)}
    close = defaultdict(list)  # pair -> [frames]
    for f in fl:
        g = gby.get(f)
        if g is None or len(g) < 2:
            continue
        g = g[g.team != ""]
        fx, fy, h = ((g.x + g.x2) / 2).values, g.y2.values, (g.y2 - g.y).values
        ids, tm = g.id.astype(int).values, g.team.values
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                if tm[a] == tm[b] and math.hypot(fx[a] - fx[b], fy[a] - fy[b]) < near * (h[a] + h[b]) / 2:
                    close[(min(ids[a], ids[b]), max(ids[a], ids[b]))].append(f)
    match_at = [dict(mm) for mm in matches]
    out = []
    for (a, b), fs in close.items():
        groups, cur = [], [fs[0]]
        for f in fs[1:]:
            if f - cur[-1] <= fps:  # within a second: the same crossing
                cur.append(f)
            else:
                groups.append(cur)
                cur = [f]
        groups.append(cur)
        for grp in groups:
            i0, i1 = idx[grp[0]], idx[grp[-1]]
            span = int(window_s * fps)
            def track_of(gid, rng):
                for i in rng:
                    t = match_at[i].get(gmap.get(gid, -1))
                    if t is not None:
                        return t
                return None
            before = [i for i in range(i0 - 1, -1, -1) if fl[i] >= grp[0] - span]
            after = [i for i in range(i1 + 1, len(fl)) if fl[i] <= grp[-1] + span]
            ab, bb = track_of(a, before), track_of(b, before)
            aa, ba = track_of(a, after), track_of(b, after)
            if None in (ab, bb, aa, ba):
                continue  # one of them not followed on both sides: can't judge this crossing
            out.append(dict(time_s=round(grp[len(grp) // 2] / fps, 2), player_a=gt_names.get(a) or f"gt#{a}",
                            player_b=gt_names.get(b) or f"gt#{b}", track_a_before=tr_inv[ab], track_a_after=tr_inv[aa],
                            track_b_before=tr_inv[bb], track_b_after=tr_inv[ba],
                            changed=bool(ab != aa or bb != ba), swapped=bool(aa == bb or ba == ab)))
    return sorted(out, key=lambda c: c["time_s"])


def _fragments(fl, matches, gt_inv, dstep, fps):
    seen, tracks = defaultdict(int), defaultdict(set)
    for mm in matches:
        for g, t in mm:
            tracks[g].add(t)
    for f, mm in zip(fl, matches):
        for g, _ in mm:
            seen[g] += 1
    mins = sum(seen.values()) * dstep / fps / 60
    pieces = sum(len(v) for v in tracks.values())
    # a player followed by one track all clip long = 0 breaks; each extra track piece is one break
    return {"breaks_per_player_minute": round((pieces - len(tracks)) / mins, 2) if mins else None,
            "players_followed": len(tracks)}


def _names(matches, gt_inv, tr_inv, gt_names, pred_names):
    right = wrong = unnamed = 0
    norm = lambda s: " ".join(str(s).lower().split())
    for mm in matches:
        for g, t in mm:
            truth, guess = gt_names.get(gt_inv[g], ""), pred_names.get(tr_inv[t], "")
            if not guess:
                unnamed += 1
            elif not truth:
                continue
            elif norm(guess) == norm(truth):
                right += 1
            else:
                wrong += 1
    named = right + wrong
    return {"named_share": round(named / max(1, named + unnamed), 3), "wrong_name_rate": round(wrong / named, 3) if named else None,
            "names_right": right, "names_wrong": wrong}


def _ball(gt, res, scale):
    """Frames where the hand-checked ball is visible: did the run put the ball within about 1 m of it?
    1 m on screen = a player's height / 1.8 at that frame. Frames labelled with no ball: did the run claim one?"""
    ball = res.csv("ball.csv", required=False)
    if ball is None:
        return {}
    bf = ball.set_index("frame")
    gb = gt[gt.kind == "ball"]
    gp = gt[gt.kind == "player"]
    hmed = gp.groupby("vframe").apply(lambda d: float(np.median(d.h))).to_dict()
    frames = sorted(set(gt.vframe) & set(bf.index.astype(int)))
    if not frames or not len(gb):
        return {}
    gbf = {int(r.vframe): ((r.x + r.x2) / 2, (r.y + r.y2) / 2) for r in gb.itertuples()}
    vis = within = found = 0
    absent = false_ball = 0
    for f in frames:
        row = bf.loc[f]
        has = str(row["kind"]) in ("seen", "filled") and pd.notna(row["x"])
        if f in gbf:
            vis += 1
            if has:
                found += 1
                px, py = float(row["x"]) * scale, float(row["y"]) * scale
                gx, gy = gbf[f]
                if math.hypot(px - gx, py - gy) <= max(4.0, hmed.get(f, 40.0) / 1.8):
                    within += 1
        else:
            absent += 1
            false_ball += has
    return {"ball_frames": vis, "ball_found": round(found / max(1, vis), 3), "ball_within_1m": round(within / max(1, vis), 3),
            "ball_false_share": round(false_ball / absent, 3) if absent else None}


def _pitch(lm, base, start, res):
    from dsv.pitch_template import POINTS
    pt = res.csv("pitch.csv", required=False)
    if pt is None:
        return {"pitch_mapped_share": 0.0}
    H = {int(r.frame): np.array([getattr(r, f"h{i}") for i in range(9)], float).reshape(3, 3) for r in pt.itertuples()}
    keys = np.array(sorted(H))
    errs, frames, mapped = [], set(), set()
    for r in lm.itertuples():
        f = int(r.frame) - base + start
        frames.add(f)
        j = np.searchsorted(keys, f)
        near = [keys[k] for k in (j - 1, j) if 0 <= k < len(keys)]
        if not near:
            continue
        k = min(near, key=lambda x: abs(x - f))
        if abs(k - f) > 2:
            continue
        mapped.add(f)
        p = H[k] @ np.array([r.x, r.y, 1.0])
        if abs(p[2]) < 1e-9:
            continue
        errs.append(float(np.hypot(*(p[:2] / p[2] - POINTS[int(r.point)]))))
    if not errs:
        return {"pitch_mapped_share": 0.0}
    return {"pitch_mapped_share": round(len(mapped) / len(frames), 3), "pitch_median_m": round(float(np.median(errs)), 2),
            "pitch_p95_m": round(float(np.percentile(errs, 95)), 2), "pitch_points": len(errs)}


# ---------------------------------------------------------------- events (whole match)

def score_events(gt_path, res, team_a, pred_names=None, tol=1.0):
    """Per event type: precision and recall with a 1 s tolerance, timing error, team right, player right."""
    gt = pd.read_csv(gt_path)
    ev = res.csv("events.csv")
    lo, hi = gt.time_s.min() - 5, gt.time_s.max() + 5
    ev = ev[ev.t.between(lo, hi)]
    to_gt_team = {"A": team_a, "B": "away" if team_a == "home" else "home"}
    out = {}
    for typ in sorted(set(gt.type) | set(ev.type)):
        g, p = gt[gt.type == typ].reset_index(drop=True), ev[ev.type == typ].reset_index(drop=True)
        pairs = []
        if len(g) and len(p):
            from scipy.optimize import linear_sum_assignment
            d = np.abs(g.time_s.values[:, None] - p.t.values[None, :])
            r, c = linear_sum_assignment(np.where(d <= tol, d, 1e6))
            pairs = [(i, j) for i, j in zip(r, c) if d[i, j] <= tol]
        tp = len(pairs)
        team_ok = sum(1 for i, j in pairs if "team" in g and to_gt_team.get(str(p.team[j])) == g.team[i])
        pl_ok = pl_n = 0
        if pred_names is not None and "player" in g:
            for i, j in pairs:
                if isinstance(g.player[i], str) and g.player[i]:
                    pl_n += 1
                    guess = pred_names.get(int(p.track[j]), "") if pd.notna(p.track[j]) else ""
                    pl_ok += guess.lower().strip() == g.player[i].lower().strip()
        out[typ] = dict(truth=len(g), found=len(p), matched=tp, precision=round(tp / len(p), 3) if len(p) else None,
                        recall=round(tp / len(g), 3) if len(g) else None,
                        mean_time_error_s=round(float(np.mean([abs(g.time_s[i] - p.t[j]) for i, j in pairs])), 2) if pairs else None,
                        team_right=round(team_ok / tp, 3) if tp and "team" in g else None,
                        player_right=round(pl_ok / pl_n, 3) if pl_n else None)
    return out


# ---------------------------------------------------------------- report

def _combine(rows):
    """Totals over several clips: counts are summed, so MOTA/IDF1/precision/recall are exact; HOTA is a weighted mean."""
    c = defaultdict(float)
    for r in rows:
        for k, v in r.get("_counts", {}).items():
            c[k] += v
    n = c["TP"] + c["FN"]
    w = [r["frames_scored"] for r in rows]
    cr = sum(r.get("crossings_n", 0) for r in rows)
    return {"det_precision": c["TP"] / max(1, c["TP"] + c["FP"]), "det_recall": c["TP"] / max(1, n),
            "MOTA": (c["TP"] - c["FP"] - c["IDSW"]) / max(1, n),
            "IDF1": c["IDTP"] / max(1, c["IDTP"] + 0.5 * c["IDFP"] + 0.5 * c["IDFN"]),
            "HOTA": float(np.average([r["HOTA"] for r in rows], weights=w)), "IDSW": int(c["IDSW"]),
            "crossings_n": cr, "crossing_switch_rate": sum(r.get("crossings_changed", 0) for r in rows) / cr if cr else None}


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def _verdict(metric, value, camera):
    m = pass_mark(metric, camera)
    if m is None or value is None:
        return ""
    lower_better = metric in ("crossing_switch_rate", "pitch_median_m", "pitch_p95_m", "wrong_name_rate")
    ok = value <= m if lower_better else value >= m
    return f"{'pass' if ok else 'below'} ({'<=' if lower_better else '>='} {m})"


def write_report(clips, events, out, run_label):
    out.mkdir(parents=True, exist_ok=True)
    keys = [("frames_scored", "Frames scored"), ("wide_share", "Share of frames in the wide view"),
            ("det_precision", "Detection precision"), ("det_recall", "Detection recall"), ("HOTA", "HOTA"), ("DetA", "HOTA detection part"),
            ("AssA", "HOTA association part"), ("IDF1", "IDF1"), ("MOTA", "MOTA"), ("IDSW", "Identity switches"),
            ("wide_IDF1", "IDF1, wide-view frames only"), ("breaks_per_player_minute", "Track breaks per player per minute"),
            ("crossings_n", "Team-mate crossings judged"), ("crossing_switch_rate", "Share of crossings ending with a changed track"),
            ("crossings_swapped", "Crossings where the two swapped"), ("named_share", "Share of player time with a name"),
            ("wrong_name_rate", "Wrong names, share of named time"), ("ball_found", "Ball found (of frames where it is visible)"),
            ("ball_within_1m", "Ball within about 1 m"), ("ball_false_share", "Ball claimed when none visible"),
            ("pitch_mapped_share", "Landmark frames with a pitch mapping"), ("pitch_median_m", "Pitch error, median (m)"),
            ("pitch_p95_m", "Pitch error, 95th percentile (m)")]
    L = [f"# Deep Scout score sheet: {run_label}", ""]
    dev = [c["clip_id"] for c in clips if c.get("split") != "test"]
    if dev:
        L += [f"Not held out (used for building or tuning): {', '.join(dev)}. Their numbers are not test results.", ""]
    for cam in ("tactical", "broadcast"):
        rows = [c for c in clips if c["camera"] == cam and c.get("split") == "test"]
        if len(rows) > 1:
            tot = _combine(rows)
            L += [f"## All {cam} test clips together", "", "| Measure | Value | Pass mark |", "| --- | --- | --- |"]
            for k, lab in (("det_precision", "Detection precision"), ("det_recall", "Detection recall"), ("HOTA", "HOTA (weighted mean)"),
                           ("IDF1", "IDF1"), ("MOTA", "MOTA"), ("IDSW", "Identity switches"), ("crossings_n", "Crossings judged"),
                           ("crossing_switch_rate", "Share of crossings ending with a changed track")):
                L.append(f"| {lab} | {_fmt(tot[k])} | {_verdict(k, tot[k], cam)} |")
            L.append("")
    for c in clips:
        L += [f"## Clip {c['clip_id']} ({c['camera']}, match {c['match_id']}, {c.get('split', 'test')})", "",
              "| Measure | Value | Pass mark |", "| --- | --- | --- |"]
        for k, lab in keys:
            if k in c:
                L.append(f"| {lab} | {_fmt(c[k])} | {_verdict(k.replace('wide_', ''), c[k], c['camera']) if not k.startswith('wide_') else ''} |")
        L.append("")
    for mid, ev in events.items():
        L += [f"## Events, match {mid}", "", "| Type | Truth | Found | Precision | Recall | Time error (s) | Team right | Player right |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for t, r in ev.items():
            L.append(f"| {t} | {r['truth']} | {r['found']} | {_fmt(r['precision'])} | {_fmt(r['recall'])} | "
                     f"{_fmt(r['mean_time_error_s'])} | {_fmt(r['team_right'])} | {_fmt(r['player_right'])} |")
        L.append("")
    (out / "score_sheet.md").write_text("\n".join(L) + "\n")
    sw = [dict(clip=c["clip_id"], **s) for c in clips for s in c.get("switches", [])]
    cr = [dict(clip=c["clip_id"], **s) for c in clips for s in c.get("crossings", [])]
    pd.DataFrame(sw).to_csv(out / "switches.csv", index=False)
    pd.DataFrame(cr).to_csv(out / "crossings.csv", index=False)
    slim = [{k: v for k, v in c.items() if k not in ("switches", "crossings")} for c in clips]
    (out / "scores.json").write_text(json.dumps(dict(run=run_label, clips=slim, events=events), indent=1, default=float))
    return out / "score_sheet.md"


def _kv(items, what):
    d = {}
    for s in items or []:
        if "=" not in s:
            raise SystemExit(f"--{what} wants MATCH_ID=VALUE, got {s!r}")
        k, v = s.split("=", 1)
        d[k.strip()] = v.strip()
    return d


def training_matches():
    f = HERE / "training_matches.txt"
    if not f.exists():
        return set()
    return {l.split("#")[0].strip() for l in f.read_text().splitlines() if l.split("#")[0].strip()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True, help="clips.csv describing the hand-checked clips")
    ap.add_argument("--results", action="append", required=True, help="MATCH_ID=path to that match's results.zip or folder")
    ap.add_argument("--names", action="append", help="MATCH_ID=CSV of track_id,player_name (the names the run or Tagger gave)")
    ap.add_argument("--events", action="append", help="MATCH_ID=CSV of hand-tagged events (time_s,type[,team][,player])")
    ap.add_argument("--team-a", action="append", help="MATCH_ID=home|away: which side the run's team A is")
    ap.add_argument("--out", default="score_sheet")
    ap.add_argument("--label", default=None, help="name for this run on the sheet, e.g. 'old tracker'")
    a = ap.parse_args(argv)
    clips_csv = Path(a.clips)
    cl = pd.read_csv(clips_csv, dtype=str).fillna("")
    results = {k: Results(v) for k, v in _kv(a.results, "results").items()}
    names = {k: {int(r.track_id): str(r.player_name) for r in pd.read_csv(v).itertuples() if str(r.player_name) not in ("", "nan")}
             for k, v in _kv(a.names, "names").items()}
    trained = training_matches()
    scored = []
    for c in cl.to_dict("records"):
        if c["match_id"] not in results:
            print(f"clip {c['clip_id']}: no --results for match {c['match_id']}, skipped")
            continue
        if c.get("split", "test") == "test" and c["match_id"] in trained:
            raise SystemExit(f"clip {c['clip_id']}: match {c['match_id']} is listed in training_matches.txt, so it can't be a test clip. "
                             "Mark the clip split=dev in clips.csv, or remove the match from that list if it was never used.")
        gd = Path(c["gt_dir"])
        c["gt_dir"] = str(gd if gd.is_absolute() else clips_csv.parent / gd)
        r = score_clip(c, results[c["match_id"]], names.get(c["match_id"]))
        scored.append(r)
        print(f"clip {c['clip_id']}: IDF1 {r.get('IDF1', 0):.3f}  HOTA {r.get('HOTA', 0):.3f}  switches {r.get('IDSW')}  "
              f"crossings changed {r.get('crossings_changed')}/{r.get('crossings_n')}")
    teams = _kv(a.team_a, "team-a")
    ev = {}
    for mid, p in _kv(a.events, "events").items():
        if mid in results:
            ev[mid] = score_events(p, results[mid], teams.get(mid, "home"), names.get(mid))
    if not scored and not ev:
        raise SystemExit("nothing scored")
    sheet = write_report(scored, ev, Path(a.out), a.label or ", ".join(f"{k}: {Path(v).name}" for k, v in _kv(a.results, "results").items()))
    print(f"score sheet -> {sheet}")


if __name__ == "__main__":
    main()

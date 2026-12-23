"""The event judge: a small model learned from the tagger's verdicts (see learn.py).

events.py logs every pair of spells it looks at ("candidates", with measurements). The rules decide
pass / duel / shot / nothing. Once a judge has been trained (models/event_judge.json), it can
  - veto a rule's event when it is confident the event is not real (P(rule's class) < VETO), and
  - add an event the rules threw away when it is confident it is real (P(class) > ADD).
With no judge file, or too few examples for a class, the rules decide alone.
"""
import json
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent.parent / "models" / "event_judge.json"
CLASSES = ["none", "pass", "duel", "shot"]
FEATS = ["same", "same_track", "gap", "dur_a", "dur_b", "dist", "seen", "ball_vmax", "ball_travel",
         "ax", "ay_c", "bx", "goal_d_a", "goal_d_b", "a_on_line", "new_track", "shot_rule"]
VETO, ADD = 0.25, 0.75
L, W = 105.0, 68.0

# what each event type in events.csv / the tagger means for the judge
TYPE_CLASS = {"pass": "pass", "throw-in": "pass", "corner": "pass", "interception": "pass", "recovery": "pass",
              "tackle/duel won": "duel", "dispossessed": "duel", "shot": "shot", "save/block": "shot", "none": "none"}


def matrix(rows, med=None):
    """Feature matrix (n x k) from candidate dicts, NaN filled with the training medians + 'missing' flags."""
    X = []
    for r in rows:
        v = []
        for k in FEATS:
            if k == "ay_c":
                x = r.get("ay")
                x = abs(float(x) - W / 2) if x is not None and x == x else np.nan
            else:
                x = r.get(k)
                x = float(x) if x is not None and x == x else np.nan
            v.append(x)
        X.append(v)
    X = np.array(X, float).reshape(-1, len(FEATS))
    miss = np.isnan(X[:, [FEATS.index("dist"), FEATS.index("ball_vmax")]]).astype(float)
    if med is None:
        med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isnan(X), med, X)
    return np.hstack([X, miss]), med


def load(path=MODEL):
    path = Path(path)
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    m["W"], m["b"] = np.array(m["W"]), np.array(m["b"])
    m["mu"], m["sd"], m["med"] = np.array(m["mu"]), np.array(m["sd"]), np.array(m["med"])
    return m


def proba(m, rows):
    X, _ = matrix(rows, m["med"])
    Z = ((X - m["mu"]) / m["sd"]) @ m["W"] + m["b"]
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def _new_events(c, cls):
    """Events for a candidate the rules threw away but the judge says is real."""
    same = bool(c["same"])
    right_x = lambda x: x  # positions in the candidate are already turned to 'attacking right'
    t, tb = float(c["t"]), float(c["t_b"])
    base = dict(half=int(c["half"]), progressive=False, into_box=False, dist_to_goal=None,
                conf=float(c["seen"]), cid=int(c["cid"]), judge=True)
    if cls == "pass":
        prog = same and c["ax"] >= 0.4 * L and (c["goal_d_a"] - c["goal_d_b"] >= 10)
        box = same and c["bx"] > L - 16.5 and abs(c["by"] - W / 2) < 20.16
        out = [dict(base, t=round(t, 2), type="pass", team=c["team"], track=int(c["track"]), to_track=int(c["to_track"]),
                    x0=c["rx0"], y0=c["ry0"], x1=c["rx1"], y1=c["ry1"], outcome="complete" if same else "intercepted",
                    progressive=bool(prog), into_box=bool(box), dist_to_goal=c["goal_d_a"])]
        if not same:
            out.append(dict(base, t=round(tb, 2), type="interception" if c["gap"] < 1.2 else "recovery", team=c["to_team"],
                            track=int(c["to_track"]), to_track=int(c["track"]), x0=c["rx1"], y0=c["ry1"],
                            x1=c["rx1"], y1=c["ry1"], outcome=""))
        return out
    if cls == "duel" and not same:
        return [dict(base, t=round(tb, 2), type="tackle/duel won", team=c["to_team"], track=int(c["to_track"]),
                     to_track=int(c["track"]), x0=c["rx1"], y0=c["ry1"], x1=c["rx1"], y1=c["ry1"], outcome="won")]
    if cls == "shot":
        return [dict(base, t=round(t, 2), type="shot", team=c["team"], track=int(c["track"]), to_track=None,
                     x0=c["rx0"], y0=c["ry0"], x1=np.nan, y1=W / 2,
                     outcome="saved/blocked" if not same else "off target/recovered", dist_to_goal=c["goal_d_a"])]
    return []


def apply(ev, cands, log=print, path=MODEL):
    """ev: list of event dicts (with cid); cands: DataFrame from events.py. Returns the new event list and
    writes the judge's probabilities into cands (columns p_none, p_pass, ...)."""
    m = load(path)
    if m is None or not len(cands):
        return ev
    rows = cands.to_dict("records")
    P = proba(m, rows)
    cls = m["classes"]
    for k, c in enumerate(cls):
        cands["p_" + c] = np.round(P[:, k], 3)
    known = set(m.get("trusted", cls))
    veto, add = set(), []
    for r, p in zip(rows, P):
        rule = r["rule"]
        rc = rule if rule in ("pass", "duel", "shot") else "none"
        if rc != "none" and rc in known and rc in cls and p[cls.index(rc)] < VETO:
            veto.add(int(r["cid"]))
        elif rc == "none" and not r["same_track"] and m.get("add_ok"):  # only once it has seen labelled misses
            k = int(np.argmax(p))
            if cls[k] != "none" and cls[k] in known and p[k] > ADD:
                add += _new_events(r, cls[k])
    out = [e for e in ev if int(e.get("cid", -1)) not in veto] + add
    cands["judge"] = ["veto" if int(c) in veto else "" for c in cands.cid]
    added = {e["cid"] for e in add}
    cands.loc[cands.cid.isin(added), "judge"] = "add"
    log(f"judge: vetoed {len(veto)} rule events, added {len(added)} missed ones (model trained on {m.get('n', '?')} verdicts)")
    return out

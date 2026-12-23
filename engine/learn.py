"""Teach the event judge from your tagger verdicts.

    python learn.py add RESULTS_FOLDER TAGS.json --name argentina_algeria
        RESULTS_FOLDER = the unzipped results (needs events.csv with a cid column and candidates.csv,
        i.e. a run made after 16 Dec 2026). TAGS.json = the tagger's "Save my tags" file for that match.
        Writes learn/<name>.csv: one row per clip you judged (measurements + the right answer).
    python learn.py train
        Trains on every learn/*.csv and writes engine/models/event_judge.json, which events.py then uses
        to veto events you would mark "not an event" (and, once you have judged missed ones, to add them).

Each verdict in the Clips tab becomes a label: Correct -> the event's class, Not an event -> none,
fixed type -> that type's class. Classes: none / pass / duel / shot (carries, fouls etc. are not judged).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dsv import judge as J

ROOT = Path(__file__).resolve().parent.parent
LEARN = ROOT / "learn"
MIN_ROWS, MIN_CLASS, MIN_MISSED = 40, 8, 30


def add(results, tags, name):
    res = Path(results)
    ev = pd.read_csv(res / "events.csv")
    cand = pd.read_csv(res / "candidates.csv")
    if "cid" not in ev.columns:
        raise SystemExit("events.csv has no cid column: re-run the match with the current engine first")
    T = json.loads(Path(tags).read_text())
    S, key = T.get("state", T), T.get("key", "")
    if key and not key.endswith(":" + str(len(ev))):
        print(f"warning: the tags were saved for a match with a different event count ({key}); check the files match")
    lab = {}
    for eid, f in sorted(S.get("evFix", {}).items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 1e9):
        if not str(eid).isdigit() or int(eid) >= len(ev) or "ok" not in f:
            continue
        e = ev.iloc[int(eid)]
        cid = int(e.cid) if pd.notna(e.cid) else -1
        if cid < 0 or cid in lab:
            continue  # carries / added goals have no candidate; first verdict per candidate wins
        if f.get("unsure") or f.get("ok") is None:
            continue
        cls = "none" if f["ok"] is False else J.TYPE_CLASS.get(f.get("type") or e.type)
        if cls:
            lab[cid] = cls
    for cid, ans in (S.get("missed") or {}).items():  # your answers in "Did we miss these?"; "unsure" teaches nothing
        cls = ans if ans in ("none", "pass", "duel", "shot") else J.TYPE_CLASS.get(ans)
        if cls:
            lab[int(cid)] = cls
    rows = cand[cand.cid.isin(lab)].copy()
    rows["label"] = rows.cid.map(lab)
    rows["match"] = name
    LEARN.mkdir(exist_ok=True)
    out = LEARN / f"{name}.csv"
    rows.to_csv(out, index=False)
    print(f"{len(rows)} judged events -> {out}  ({rows.label.value_counts().to_dict()})")
    return out


def train(out=None, l2=1.0):
    from scipy.optimize import minimize
    fs = sorted(LEARN.glob("*.csv"))
    if not fs:
        raise SystemExit("no learn/*.csv yet: run 'learn.py add' first")
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    cnt = d.label.value_counts()
    classes = [c for c in J.CLASSES if cnt.get(c, 0) > 0]
    if len(d) < MIN_ROWS or len(classes) < 2:
        raise SystemExit(f"only {len(d)} verdicts over {len(classes)} classes: need {MIN_ROWS}+ over 2+ classes")
    X, med = J.matrix(d.to_dict("records"))
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-3)  # constant columns: no divide by 0 after rounding
    Z = (X - mu) / sd
    y = np.array([classes.index(c) for c in d.label])
    k, n = len(classes), Z.shape[1]
    w = np.bincount(y, minlength=k).astype(float)
    sw = (len(y) / (k * np.maximum(w, 1)))[y]  # balance the classes (passes far outnumber shots)

    def loss(q):
        W, b = q[:n * k].reshape(n, k), q[n * k:]
        L = Z @ W + b
        L -= L.max(1, keepdims=True)
        P = np.exp(L)
        P /= P.sum(1, keepdims=True)
        f = -(sw * np.log(P[np.arange(len(y)), y] + 1e-12)).sum() / sw.sum() + l2 * (W ** 2).sum() / (2 * len(y))
        G = P.copy()
        G[np.arange(len(y)), y] -= 1
        G *= sw[:, None] / sw.sum()
        return f, np.concatenate([(Z.T @ G + l2 * W / len(y)).ravel(), G.sum(0)])
    r = minimize(loss, np.zeros(n * k + k), jac=True, method="L-BFGS-B")
    W, b = r.x[:n * k].reshape(n, k), r.x[n * k:]
    pred = np.argmax(Z @ W + b, 1)
    missed = int((~d.rule.isin(["pass", "duel", "shot"])).sum())
    m = dict(version=1, classes=classes, trusted=[c for c in classes if cnt.get(c, 0) >= MIN_CLASS],
             add_ok=missed >= MIN_MISSED, n=int(len(d)), matches=sorted(d.match.unique().tolist()),
             train_acc=round(float((pred == y).mean()), 3), feats=J.FEATS,
             W=W.round(5).tolist(), b=b.round(5).tolist(), mu=mu.round(5).tolist(), sd=sd.round(5).tolist(),
             med=np.asarray(med).round(5).tolist())
    out = Path(out or J.MODEL)
    out.write_text(json.dumps(m))
    print(f"judge trained on {m['n']} verdicts from {len(m['matches'])} match(es): classes {classes}, "
          f"trusted {m['trusted']}, add missed events: {m['add_ok']}, training accuracy {m['train_acc']} -> {out}")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add"); a.add_argument("results"); a.add_argument("tags"); a.add_argument("--name", required=True)
    sub.add_parser("train")
    x = ap.parse_args()
    add(x.results, x.tags, x.name) if x.cmd == "add" else train()

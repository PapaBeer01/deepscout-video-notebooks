"""Scores for detection and tracking, computed the same way as the standard TrackEval library.

CLEAR (MOTA, ID switches), Identity (IDF1) and HOTA below follow TrackEval's published code
(github.com/JonathonLuiten/TrackEval, MIT licence, (c) 2020 Jonathon Luiten), rewritten for current numpy so
the numbers mean the same as published tracking results. test_eval.py checks them against TrackEval itself.

Every function takes one "sequence" in this form (the same one TrackEval uses):
    gt_ids[t]      int array of ground-truth ids present at time step t (ids 0..num_gt_ids-1)
    tr_ids[t]      int array of tracker ids present at time step t (ids 0..num_tracker_ids-1)
    sim[t]         IoU matrix, shape (len(gt_ids[t]), len(tr_ids[t]))
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = np.finfo("float").eps
ALPHAS = np.arange(0.05, 0.99, 0.05)


def iou(a, b):
    """IoU between boxes a (n x 4) and b (m x 4), as x1, y1, x2, y2."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = aa[:, None] + bb[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, EPS), 0.0)


def _counts(seq):
    n_gt = 1 + max([int(x.max()) for x in seq["gt_ids"] if len(x)] or [-1])
    n_tr = 1 + max([int(x.max()) for x in seq["tr_ids"] if len(x)] or [-1])
    return n_gt, n_tr, sum(len(x) for x in seq["gt_ids"]), sum(len(x) for x in seq["tr_ids"])


def clear(seq, threshold=0.5):
    """MOTA, ID switches, misses, false positives, fragmentations (TrackEval CLEAR)."""
    n_gt, n_tr, n_gt_dets, n_tr_dets = _counts(seq)
    r = dict(TP=0, FN=0, FP=0, IDSW=0, Frag=0, MT=0, PT=0, ML=0, MOTP_sum=0.0)
    if n_tr_dets == 0 or n_gt_dets == 0:
        r["FN"], r["FP"], r["ML"] = n_gt_dets, n_tr_dets, n_gt
        return _clear_final(r, [])
    gt_count, gt_matched, gt_frag = np.zeros(n_gt), np.zeros(n_gt), np.zeros(n_gt)
    prev_tr, prev_step_tr = np.full(n_gt, np.nan), np.full(n_gt, np.nan)
    matches = []  # per step: (gt id, tracker id) pairs, kept for crossing and naming checks
    for g, k, s in zip(seq["gt_ids"], seq["tr_ids"], seq["sim"]):
        if not len(g):
            r["FP"] += len(k)
            matches.append([])
            continue
        if not len(k):
            r["FN"] += len(g)
            gt_count[g] += 1
            matches.append([])
            continue
        sm = 1000 * (k[None, :] == prev_step_tr[g[:, None]]) + s
        sm[s < threshold - EPS] = 0
        rows, cols = linear_sum_assignment(-sm)
        ok = sm[rows, cols] > EPS
        rows, cols = rows[ok], cols[ok]
        mg, mt = g[rows], k[cols]
        pm = prev_tr[mg]
        r["IDSW"] += int(np.sum(~np.isnan(pm) & (mt != pm)))
        gt_count[g] += 1
        gt_matched[mg] += 1
        not_prev = np.isnan(prev_step_tr)
        prev_tr[mg] = mt
        prev_step_tr[:] = np.nan
        prev_step_tr[mg] = mt
        gt_frag += not_prev & ~np.isnan(prev_step_tr)
        r["TP"] += len(mg)
        r["FN"] += len(g) - len(mg)
        r["FP"] += len(k) - len(mg)
        r["MOTP_sum"] += float(s[rows, cols].sum())
        matches.append(list(zip(mg.tolist(), mt.tolist())))
    seen = gt_count > 0
    ratio = gt_matched[seen] / gt_count[seen]
    r["MT"] = int(np.sum(ratio > 0.8))
    r["PT"] = int(np.sum(ratio >= 0.2)) - r["MT"]
    r["ML"] = n_gt - r["MT"] - r["PT"]
    r["Frag"] = int(np.sum(gt_frag[gt_frag > 0] - 1))
    return _clear_final(r, matches)


def _clear_final(r, matches):
    n = max(1, r["TP"] + r["FN"])
    r["MOTA"] = (r["TP"] - r["FP"] - r["IDSW"]) / n
    r["MOTP"] = r["MOTP_sum"] / max(1, r["TP"])
    r["Recall"] = r["TP"] / n
    r["Precision"] = r["TP"] / max(1, r["TP"] + r["FP"])
    r["matches"] = matches
    return r


def identity(seq, threshold=0.5):
    """IDF1, IDP, IDR (TrackEval Identity): the best one-to-one pairing of whole tracks over the clip."""
    n_gt, n_tr, n_gt_dets, n_tr_dets = _counts(seq)
    if n_tr_dets == 0 or n_gt_dets == 0:
        return dict(IDTP=0, IDFN=n_gt_dets, IDFP=n_tr_dets, IDF1=0.0, IDR=0.0, IDP=0.0, pairs={})
    pot = np.zeros((n_gt, n_tr))
    gc, tc = np.zeros(n_gt), np.zeros(n_tr)
    for g, k, s in zip(seq["gt_ids"], seq["tr_ids"], seq["sim"]):
        if len(g) and len(k):
            mg, mk = np.nonzero(s >= threshold)
            np.add.at(pot, (g[mg], k[mk]), 1)
        gc[g] += 1
        tc[k] += 1
    n = n_gt + n_tr
    fp, fn = np.zeros((n, n)), np.zeros((n, n))
    fp[n_gt:, :n_tr] = 1e10
    fn[:n_gt, n_tr:] = 1e10
    for i in range(n_gt):
        fn[i, :n_tr] = gc[i]
        fn[i, n_tr + i] = gc[i]
    for j in range(n_tr):
        fp[:n_gt, j] = tc[j]
        fp[j + n_gt, j] = tc[j]
    fn[:n_gt, :n_tr] -= pot
    fp[:n_gt, :n_tr] -= pot
    rows, cols = linear_sum_assignment(fn + fp)
    idfn, idfp = int(fn[rows, cols].sum()), int(fp[rows, cols].sum())
    idtp = int(gc.sum() - idfn)
    pairs = {int(a): int(b) for a, b in zip(rows, cols) if a < n_gt and b < n_tr}
    return dict(IDTP=idtp, IDFN=idfn, IDFP=idfp, IDF1=idtp / max(1, idtp + 0.5 * idfp + 0.5 * idfn),
                IDR=idtp / max(1, idtp + idfn), IDP=idtp / max(1, idtp + idfp), pairs=pairs)


def hota(seq):
    """HOTA = sqrt(detection accuracy x association accuracy), averaged over IoU thresholds 0.05..0.95 (TrackEval)."""
    n_gt, n_tr, n_gt_dets, n_tr_dets = _counts(seq)
    A = len(ALPHAS)
    if n_tr_dets == 0 or n_gt_dets == 0:
        return dict(HOTA=0.0, DetA=0.0, AssA=0.0, DetRe=0.0, DetPr=0.0, AssRe=0.0, AssPr=0.0, LocA=1.0)
    pot = np.zeros((n_gt, n_tr))
    gc, tc = np.zeros((n_gt, 1)), np.zeros((1, n_tr))
    for g, k, s in zip(seq["gt_ids"], seq["tr_ids"], seq["sim"]):
        if len(g) and len(k):
            den = s.sum(0)[None, :] + s.sum(1)[:, None] - s
            si = np.zeros_like(s)
            m = den > EPS
            si[m] = s[m] / den[m]
            pot[g[:, None], k[None, :]] += si
        gc[g] += 1
        tc[0, k] += 1
    gas = pot / (gc + tc - pot)
    mc = [np.zeros_like(pot) for _ in ALPHAS]
    TP, FN, FP, Loc = np.zeros(A), np.zeros(A), np.zeros(A), np.zeros(A)
    for g, k, s in zip(seq["gt_ids"], seq["tr_ids"], seq["sim"]):
        if not len(g):
            FP += len(k)
            continue
        if not len(k):
            FN += len(g)
            continue
        rows, cols = linear_sum_assignment(-(gas[g[:, None], k[None, :]] * s))
        for a, alpha in enumerate(ALPHAS):
            ok = s[rows, cols] >= alpha - EPS
            r_, c_ = rows[ok], cols[ok]
            TP[a] += len(r_)
            FN[a] += len(g) - len(r_)
            FP[a] += len(k) - len(r_)
            if len(r_):
                Loc[a] += s[r_, c_].sum()
                mc[a][g[r_], k[c_]] += 1
    AssA, AssRe, AssPr = np.zeros(A), np.zeros(A), np.zeros(A)
    for a in range(A):
        m = mc[a]
        AssA[a] = np.sum(m * (m / np.maximum(1, gc + tc - m))) / max(1, TP[a])
        AssRe[a] = np.sum(m * (m / np.maximum(1, gc))) / max(1, TP[a])
        AssPr[a] = np.sum(m * (m / np.maximum(1, tc))) / max(1, TP[a])
    DetA = TP / np.maximum(1, TP + FN + FP)
    H = np.sqrt(DetA * AssA)
    return dict(HOTA=float(H.mean()), DetA=float(DetA.mean()), AssA=float(AssA.mean()),
                DetRe=float((TP / np.maximum(1, TP + FN)).mean()), DetPr=float((TP / np.maximum(1, TP + FP)).mean()),
                AssRe=float(AssRe.mean()), AssPr=float(AssPr.mean()),
                LocA=float((np.maximum(1e-10, Loc) / np.maximum(1e-10, TP)).mean()))

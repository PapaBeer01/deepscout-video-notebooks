"""Team split by shirt colour, decided per tracklet (a whole track), not per frame."""
import cv2
import numpy as np
from sklearn.cluster import KMeans


def shirt_feature(frame, box, cfg):
    """Median Lab colour of the shirt area with grass pixels removed. None if too little is visible."""
    x1, y1, x2, y2 = box.astype(int)
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 10:
        return None
    crop = frame[max(0, y1 + int(0.15 * bh)):max(0, y1 + int(0.5 * bh)), max(0, x1 + int(0.2 * bw)):max(0, x2 - int(0.2 * bw))]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lo = np.array([cfg.grass_h[0], cfg.grass_s_min, cfg.grass_v_min], np.uint8)
    hi = np.array([cfg.grass_h[1], 255, 255], np.uint8)
    keep = cv2.inRange(hsv, lo, hi) == 0
    if keep.sum() < 6:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[keep].astype(np.float32)
    return np.median(lab, axis=0)


def assign_teams(track_feats, track_len):
    """track_feats: {tid: [Lab feature,...]}. Returns ({tid: 'A'|'B'|'other'}, {'A': bgr, 'B': bgr, 'other': bgr}).

    Tracklet colours are clustered into 4 groups; the two groups covering the most player-frames are
    the teams, the rest (referees, keepers, odd tracks) are 'other'. Keepers are moved to their team
    in stage 2, once we know which half of the pitch they stand in.
    """
    tids = [t for t, fs in track_feats.items() if len(fs) >= 2]
    if len(tids) < 4:
        return {t: "other" for t in track_feats}, {}
    X = np.array([np.median(np.array(track_feats[t]), axis=0) for t in tids])
    w = np.array([track_len[t] for t in tids], float)
    k = min(4, len(tids))
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X, sample_weight=w)
    mass = np.bincount(km.labels_, weights=w, minlength=k)
    order = np.argsort(-mass)
    a, b = order[0], order[1]
    ca, cb = km.cluster_centers_[a], km.cluster_centers_[b]
    gap = np.linalg.norm(ca - cb)
    out = {}
    for t in track_feats:
        fs = track_feats[t]
        if not fs:
            out[t] = "other"
            continue
        f = np.median(np.array(fs), axis=0)
        da, db = np.linalg.norm(f - ca), np.linalg.norm(f - cb)
        dmin = min(da, db)
        # far from both team colours, or sitting in one of the small clusters -> referee / keeper / other
        lab = km.predict(f[None])[0]
        if dmin > 0.6 * gap or (lab not in (a, b) and dmin > 0.35 * gap):
            out[t] = "other"
        else:
            out[t] = "A" if da <= db else "B"

    def to_bgr(c):
        return tuple(int(v) for v in cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_LAB2BGR)[0, 0])

    return out, {"A": to_bgr(ca), "B": to_bgr(cb), "other": (170, 170, 170)}

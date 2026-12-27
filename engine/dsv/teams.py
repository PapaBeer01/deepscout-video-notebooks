"""Team split by shirt colour, decided per tracklet (a whole track), not per frame."""
import cv2
from collections import defaultdict
import numpy as np
from sklearn.cluster import KMeans


def pitch_ref(frame, cfg):
    """Median HSV of this frame's grass (the pitch's own green)."""
    hsv = cv2.cvtColor(cv2.resize(frame, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2HSV).reshape(-1, 3)
    g = hsv[(hsv[:, 0] >= cfg.grass_h[0]) & (hsv[:, 0] <= cfg.grass_h[1]) &
            (hsv[:, 1] >= cfg.grass_s_min) & (hsv[:, 2] >= cfg.grass_v_min)]
    return np.median(g, axis=0) if len(g) > 50 else None


def _grass_beside(frame, box, cfg):
    """The grass right beside the player: one HSV colour from the strip on his left, one from his right. A pitch is mown
    in light and dark stripes; next to the frame's average green, the other stripe used to pass for shirt, and a white
    shirt mixed with dark grass came out as a dark grey-green one."""
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    m = max(5, int(round(0.6 * (x2 - x1))))
    ya, yb = max(0, y1), min(h, y2)
    out = []
    for xa, xb in ((x1 - 1 - m, x1 - 1), (x2 + 1, x2 + 1 + m)):
        s = frame[ya:yb, max(0, xa):max(0, min(w, xb))]
        if s.shape[0] < 4 or s.shape[1] < 3:
            continue
        q = cv2.cvtColor(s, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        g = q[(q[:, 0] >= cfg.grass_h[0]) & (q[:, 0] <= cfg.grass_h[1]) & (q[:, 1] >= cfg.grass_s_min) & (q[:, 2] >= cfg.grass_v_min)]
        if len(g) >= 0.4 * len(q):  # mostly grass, not another player or a board
            out.append(np.median(g, axis=0))
    return out


def shirt_feature(frame, box, cfg, ref=None):
    """Median Lab colour of the shirt area with grass pixels removed. None if too little is visible.
    Only pixels close to THIS pitch's green (ref, from pitch_ref) count as grass, so a green kit
    (Algeria, Celtic, Mexico...) is kept. Without ref, falls back to the wide grass hue range."""
    x1, y1, x2, y2 = box.astype(int)
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 10:
        return None
    if y2 >= frame.shape[0] - 3 and bh < 1.6 * bw:
        return None  # cut off by the bottom of the picture: only a head is in shot, not a shirt
    crop = frame[max(0, y1 + int(0.15 * bh)):max(0, y1 + int(0.5 * bh)), max(0, x1 + int(0.2 * bw)):max(0, x2 - int(0.2 * bw))]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if ref is not None:
        h = hsv.astype(np.int16)
        near = ((np.abs(h[..., 0] - ref[0]) <= 7) & (np.abs(h[..., 1] - ref[1]) <= 50) &
                (np.abs(h[..., 2] - ref[2]) <= 45))
        for r in _grass_beside(frame, (x1, y1, x2, y2), cfg):  # never greyer than the grass, or it eats a grey shirt
            near |= ((np.abs(h[..., 0] - r[0]) <= 5) & (np.abs(h[..., 1] - r[1]) <= 60) & (np.abs(h[..., 2] - r[2]) <= 30) &
                     (h[..., 1] >= 0.72 * ref[1]))
        keep = ~near
    else:
        lo = np.array([cfg.grass_h[0], cfg.grass_s_min, cfg.grass_v_min], np.uint8)
        hi = np.array([cfg.grass_h[1], 255, 255], np.uint8)
        keep = cv2.inRange(hsv, lo, hi) == 0
    if keep.sum() < 6:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[keep].astype(np.float32)
    return np.median(lab, axis=0)


def kit_lab(hexes):
    """'#75aadb,#00843d' -> two Lab colours (the kits you confirmed before the run)."""
    out = []
    for h in hexes.split(","):
        h = h.strip().lstrip("#")
        rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
        out.append(cv2.cvtColor(np.uint8([[rgb[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32))
    return out


def assign_teams(track_feats, track_len, kits=None):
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
    if kits:  # you told us the kits: take the colour group nearest to each, so a third colour can't become a team.
        # Brightness counts half: sun and shade change it far more than the kit's own hue
        w3 = np.array([0.5, 1, 1])
        D = np.array([[np.linalg.norm((c - q) * w3) for c in km.cluster_centers_] for q in kit_lab(kits)])
        # a team is on the pitch in numbers: a handful of staff in black must not become the team in dark shirts
        big = [i for i in range(k) if mass[i] >= 0.12 * mass.sum()]
        big = big if len(big) >= 2 else list(range(k))
        a, b = min(((i, j) for i in big for j in big if i != j), key=lambda ij: D[0, ij[0]] + D[1, ij[1]])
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


def split_switches(S, min_run=6, smooth=5):
    """A track that jumps from one player to another (two players crossing) keeps the shirt colour of its
    first stretch, so a white player can end up counted as navy. Using the shirt colour sampled along the
    whole track, split it into separate tracks where the colour group changes for good. Returns #splits."""
    featf = S.get("featf")
    if not featf:
        return 0
    tlen = defaultdict(int)
    for r in S["rows"]:
        tlen[r[3]] += 1
    teams, _ = assign_teams(S["feats"], tlen)
    cen = {}
    for tm in ("A", "B"):
        fs = [np.median(np.array(S["feats"][t]), axis=0) for t in teams if teams[t] == tm and S["feats"].get(t)]
        if fs:
            cen[tm] = np.median(np.array(fs), axis=0)
    if len(cen) < 2:
        return 0
    gap = float(np.linalg.norm(cen["A"] - cen["B"]))

    def lab(f):
        da, db = np.linalg.norm(f - cen["A"]), np.linalg.norm(f - cen["B"])
        if min(da, db) > 0.6 * gap:
            return "o"  # referee / keeper / staff colour
        return "A" if da < db else "B"

    cuts = {}
    for tid, ff in featf.items():
        if len(ff) < 2 * min_run:
            continue
        ls = [lab(f) for _, f in ff]
        # majority over a small window, to ignore single bad samples (shadow, overlap)
        sm = []
        for i in range(len(ls)):
            w = ls[max(0, i - smooth // 2):i + smooth // 2 + 1]
            sm.append(max(set(w), key=w.count))
        runs, start = [], 0
        for i in range(1, len(sm) + 1):
            if i == len(sm) or sm[i] != sm[start]:
                runs.append((sm[start], start, i))
                start = i
        runs = [r for r in runs if r[2] - r[1] >= min_run]
        frames_cut = []
        for (l1, a1, b1), (l2, a2, b2) in zip(runs, runs[1:]):
            if l1 != l2:
                frames_cut.append(ff[a2][0])
        if frames_cut:
            cuts[tid] = (frames_cut, ff)
    if not cuts:
        return 0
    nxt = max([r[3] for r in S["rows"]] + [S.get("nextid", 0)]) + 1
    newid = {}
    for tid, (fc, ff) in cuts.items():
        ids = [tid]
        for _ in fc:
            ids.append(nxt)
            nxt += 1
        newid[tid] = (fc, ids)
        for k, nid in enumerate(ids):
            lo = fc[k - 1] if k > 0 else -1
            hi = fc[k] if k < len(fc) else 10 ** 12
            seg = [f for fr, f in ff if lo <= fr < hi]
            S["feats"][nid] = seg[:25]
            S["featf"][nid] = [(fr, f) for fr, f in ff if lo <= fr < hi]
    rows = []
    for r in S["rows"]:
        if r[3] in newid:
            fc, ids = newid[r[3]]
            k = sum(r[0] >= c for c in fc)
            if k:
                r = r[:3] + (ids[k],) + r[4:]
        rows.append(r)
    S["rows"] = rows
    roles = S.get("roles", {})
    for tid, (fc, ids) in newid.items():
        for nid in ids[1:]:
            roles[nid] = dict(roles.get(tid, {"player": 1}))
    return sum(len(v[0]) for v in cuts.values())

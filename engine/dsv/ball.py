"""Ball finding: cheap blob candidates per frame, then one best path over the whole clip.

A football in a wide shot is only 5-12 pixels, so a detector alone misses it most of the time.
Each frame we list a few small, round, bright, non-grass blobs on the pitch (plus any YOLO ball
detections). Afterwards a shortest-path search picks, across all frames, the sequence of candidates
that is most ball-like AND moves at a physically possible speed. Gaps are allowed and bridged.
"""
import math

import cv2
import numpy as np

PLAYER_M = 1.8  # typical player height in metres, used as the on-screen ruler


def height_model(pboxes):
    """Player box height as a function of foot y (perspective). Returns f(y) -> pixels."""
    if len(pboxes) == 0:
        return lambda y: 40.0
    hs = pboxes[:, 3] - pboxes[:, 1]
    ys = pboxes[:, 3]
    med = float(np.median(hs))
    if len(pboxes) < 6 or np.ptp(ys) < 50:
        return lambda y: med
    a, b = np.polyfit(ys, hs, 1)
    lo, hi = float(np.percentile(hs, 5)), float(np.percentile(hs, 95))
    return lambda y: float(np.clip(a * y + b, lo * 0.7, hi * 1.3))


def candidates(frame, field, cfg, pboxes, yolo_balls=None, yolo_conf=None, k=10):
    """Return list of (x, y, score, player_h_px) for one frame."""
    h, w = frame.shape[:2]
    hfun = height_model(pboxes)
    region = cv2.resize(field.region, (w, h), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lo = np.array([cfg.grass_h[0], cfg.grass_s_min, cfg.grass_v_min], np.uint8)
    hi = np.array([cfg.grass_h[1], 255, 255], np.uint8)
    grass = cv2.inRange(hsv, lo, hi)
    gint = cv2.integral((grass > 0).astype(np.uint8))
    cand = cv2.bitwise_and(cv2.bitwise_not(grass), region)
    for b in pboxes:  # a player's body is not the ball; keep the bottom of the box (ball at feet)
        x1, y1, x2, y2 = b.astype(int)
        cut = int(y1 + 0.72 * (y2 - y1))
        cand[max(0, y1):max(0, cut), max(0, x1):max(0, x2)] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(cand, 8)
    out = []
    feet = np.c_[(pboxes[:, 0] + pboxes[:, 2]) / 2, pboxes[:, 3]] if len(pboxes) else np.zeros((0, 2))
    for i in range(1, n):
        bw, bh, area = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT], st[i, cv2.CC_STAT_AREA]
        cx, cy = cen[i]
        ph = hfun(cy)
        d = 0.13 * ph  # expected ball diameter in pixels at this depth
        size = max(bw, bh)
        if size < max(2.0, 0.4 * d) or size > 2.2 * d + 2:
            continue
        aspect = min(bw, bh) / max(bw, bh)
        if aspect < 0.45:
            continue
        fill = area / float(bw * bh)
        if fill < 0.4:
            continue
        x0, y0 = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP]
        # the ball lies on grass: the ring around the blob must be mostly grass
        r = int(max(3, d))
        ax, ay, bx, by = max(0, x0 - r), max(0, y0 - r), min(w, x0 + bw + r), min(h, y0 + bh + r)
        outer = gint[by, bx] - gint[ay, bx] - gint[by, ax] + gint[ay, ax]
        inner = gint[y0 + bh, x0 + bw] - gint[y0, x0 + bw] - gint[y0 + bh, x0] + gint[y0, x0]
        ring_area = (bx - ax) * (by - ay) - bw * bh
        if ring_area <= 0 or (outer - inner) / ring_area < 0.45:
            continue
        px = hsv[y0:y0 + bh, x0:x0 + bw][lab[y0:y0 + bh, x0:x0 + bw] == i]
        v, s = float(px[:, 2].mean()), float(px[:, 1].mean())
        white = np.clip((v - 110) / 110, 0, 1) * np.clip((150 - s) / 120, 0, 1)
        size_fit = math.exp(-(math.log(max(size, 1) / d) ** 2) / (2 * 0.45 ** 2))
        score = size_fit * (0.5 + 0.5 * aspect) * (0.35 + 0.65 * white)
        if len(feet):
            dist = float(np.min(np.hypot(feet[:, 0] - cx, feet[:, 1] - cy))) / ph
            score *= 0.6 + 0.4 * math.exp(-dist / 3.0)
        if len(pboxes):  # socks and boots look like a ball; open grass is more convincing
            inside = (pboxes[:, 0] <= cx) & (cx <= pboxes[:, 2]) & (pboxes[:, 1] <= cy) & (cy <= pboxes[:, 3] + 2)
            if inside.any():
                score *= 0.5
        if score > 0.12:
            out.append((float(cx), float(cy), float(score), ph))
    if yolo_balls is not None:
        for b, c in zip(yolo_balls, yolo_conf):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if field.on_field(cx, cy, margin=8):
                out.append((float(cx), float(cy), float(0.55 + 0.45 * c), hfun(cy)))
    out.sort(key=lambda t: -t[2])
    return out[:k]


def solve_path(frames, cfg):
    """frames: list of dicts {t, seg, cands:[(x,y,score,ph)]}. Returns list of (x,y,kind) or None per frame.

    kind is 'seen' for a picked candidate, 'filled' for a bridged gap.
    """
    N = len(frames)
    MISS, REACQ, G = 0.72, 1.3, cfg.ball_gap_frames
    INF = float("inf")
    B = [0.0] + [INF] * N          # best cost with no active path before frame f
    Bp = [None] * (N + 1)          # back-pointer: ('miss',) or ('end', f, j)
    dp, ptr = [], []
    for f in range(N):
        fr = frames[f]
        cur, cp = [], []
        for (x, y, s, ph) in fr["cands"]:
            best, bp = B[f] + REACQ, ("start",)
            for g in range(1, G + 1):
                pf = f - g
                if pf < 0 or frames[pf]["seg"] != fr["seg"]:
                    break
                dt = fr["t"] - frames[pf]["t"]
                for j, (px, py, ps, pph) in enumerate(frames[pf]["cands"]):
                    vmax = cfg.ball_max_speed_mps * ((ph + pph) / 2 / PLAYER_M) * dt + 0.5 * ph
                    dist = math.hypot(x - px, y - py)
                    if dist > vmax:
                        continue
                    c = dp[pf][j] + 0.6 * (dist / vmax) ** 2 + MISS * (g - 1)
                    if c < best:
                        best, bp = c, ("node", pf, j)
            cur.append(best + (1.0 - s))
            cp.append(bp)
        dp.append(cur)
        ptr.append(cp)
        # update "no active path" cost for next frame
        best, bp = B[f] + MISS, ("miss",)
        for j, c in enumerate(cur):
            if c < best:
                best, bp = c, ("end", f, j)
        B[f + 1], Bp[f + 1] = best, bp
    # backtrack
    res = [None] * N
    f = N
    while f > 0:
        bp = Bp[f]
        if bp[0] == "miss":
            f -= 1
            continue
        _, cf, j = bp
        while True:
            x, y, _, _ = frames[cf]["cands"][j]
            res[cf] = (x, y, "seen")
            p = ptr[cf][j]
            if p[0] == "start":
                f = cf
                break
            _, pf, pj = p
            px, py = frames[pf]["cands"][pj][:2]
            for m in range(pf + 1, cf):  # fill the skipped frames along a straight line
                a = (frames[m]["t"] - frames[pf]["t"]) / (frames[cf]["t"] - frames[pf]["t"])
                res[m] = (px + a * (x - px), py + a * (y - py), "filled")
            cf, j = pf, pj
    return res


def count_skipped_as_seen(path, every):
    """The ball model only looks at every `every`-th frame. A frame it skipped on purpose, between two sightings, is
    not a hidden ball: it used to be written down as "filled", which halved "ball seen" and with it the verifier's trust."""
    if every <= 1:
        return path
    seen = [i for i, p in enumerate(path) if p and p[2] == "seen"]
    for a, b in zip(seen, seen[1:]):
        if 1 < b - a <= every:
            for i in range(a + 1, b):
                if path[i]:
                    path[i] = (path[i][0], path[i][1], "seen")
    return path


def mark_shirts(frames, rows, weight=0.4):
    """Down-weight candidates on a player's upper body. A white number on a dark shirt looks like a ball to the model
    (and a white shirt has no such thing, so only one team seemed to have the ball). A ball on the grass can be in front
    of a player's legs but never of his chest: anyone that near the ball in the picture stands behind it, higher up."""
    F = np.array([bf["f"] for bf in frames])
    todo = {}
    for r in rows:
        todo.setdefault(r[3], []).append((r[0], *r[4:8]))
    on = [[] for _ in frames]
    for p in todo.values():
        p = np.array(sorted(p), float)
        i0, i1 = np.searchsorted(F, p[0, 0]), np.searchsorted(F, p[-1, 0], side="right")
        if i1 <= i0:
            continue
        B = np.stack([np.interp(F[i0:i1], p[:, 0], p[:, c]) for c in (1, 2, 3, 4)], 1)
        for i, b in zip(range(i0, i1), B):
            on[i].append(b)
    marked = 0
    for bf, b in zip(frames, on):
        if not b or not bf["cands"]:
            continue
        b, c = np.array(b), np.array([q[:2] for q in bf["cands"]], float)
        h = b[:, 3] - b[:, 1]
        hit = ((c[:, None, 0] >= b[None, :, 0]) & (c[:, None, 0] <= b[None, :, 2]) &
               (c[:, None, 1] >= b[None, :, 1] + 0.08 * h) & (c[:, None, 1] <= b[None, :, 1] + 0.6 * h)).any(1)
        if hit.any():
            bf["cands"] = [(q[0], q[1], q[2] * weight, q[3]) if k else q for q, k in zip(bf["cands"], hit)]
            marked += int(hit.sum())
    return marked


def mark_static(frames, window=20, share=0.7):
    """Down-weight candidates that stay at the same spot on the pitch (after removing camera motion).

    Pitch marks, boards and bottles stay put while the camera pans; the ball rarely stays still
    for long during play. frames[i]['M'] is the 3x3 camera transform from frame i-1 to frame i.
    """
    n, marked = len(frames), 0
    for i in range(n):
        fr = frames[i]
        if not fr["cands"]:
            continue
        pts = np.array([c[:2] for c in fr["cands"]], float)
        rad = np.array([max(3.0, 0.1 * c[3]) for c in fr["cands"]])
        hits, total = np.zeros(len(pts)), 0
        for direction in (1, -1):
            T = np.eye(3)
            j = i
            for _ in range(window):
                if direction == 1:
                    j += 1
                    if j >= n or frames[j]["seg"] != fr["seg"]:
                        break
                    T = frames[j]["M"] @ T
                else:
                    if j - 1 < 0 or frames[j - 1]["seg"] != fr["seg"]:
                        break
                    T = T @ np.linalg.inv(frames[j]["M"])
                    j -= 1
                total += 1
                if not frames[j]["cands"]:
                    continue
                q = pts @ T[:2, :2].T + T[:2, 2]
                other = np.array([c[:2] for c in frames[j]["cands"]], float)
                d = np.min(np.hypot(q[:, None, 0] - other[None, :, 0], q[:, None, 1] - other[None, :, 1]), axis=1)
                hits += d < rad
        if total >= 6:
            new = []
            for c, hcount in zip(fr["cands"], hits):
                if hcount / total > share:
                    c = (c[0], c[1], c[2] * 0.25, c[3])
                    marked += 1
                new.append(c)
            fr["cands"] = new
    return marked

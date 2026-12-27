"""Pitch-line check and fine-tuning for the screen -> pitch mapping.

The white pitch markings are found in the frame; the template's lines are projected with a candidate
homography and we measure how far they land from real white lines. That score rejects wrong pitch
readings (from any keypoint model) and a small optimisation snaps good ones onto the lines.
"""
import cv2
import numpy as np

from .pitch_draw import LINES
from .pitch_template import BOX_L, L, R, W


def _arcs():
    """The two penalty arcs (outside the box), which pitch_draw leaves out."""
    out = []
    for cx, s in ((11.0, 1), (L - 11.0, -1)):
        a = np.arccos((BOX_L - 11.0) / R)
        t = np.linspace(-a, a, 24)
        out.append(list(zip(cx + s * R * np.cos(t), W / 2 + R * np.sin(t))))
    return out


TEMPLATE_LINES = LINES + _arcs()

SCALE = 0.5   # work at half resolution
PALE = 0.85   # share of the grass's own colour strength below which a bright thin thing counts as white
CLIP = 8.0    # px (at half res): residual cap, so a missing or hidden line costs a fixed amount


def _samples(step=0.5):
    pts = []
    for pl in TEMPLATE_LINES:
        for (x0, y0), (x1, y1) in zip(pl, pl[1:]):
            n = max(1, int(np.hypot(x1 - x0, y1 - y0) / step))
            t = np.linspace(0, 1, n, endpoint=False)
            pts.append(np.c_[x0 + t * (x1 - x0), y0 + t * (y1 - y0)])
    return np.vstack(pts)


SAMPLES = _samples()
FIT_SAMPLES = SAMPLES[::2]  # one point a metre is plenty for the optimiser; the score still uses them all


def white_map(img, boxes=None):
    """The white pitch markings at half resolution (True = line)."""
    small = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))
    region = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    inner = cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))  # keeps board adverts out
    # a thin line far away mixes with the grass next to it and is pale green, not white: on a strongly coloured pitch
    # (Tottenham, late sun) it is told apart by being much paler than THIS pitch's own green
    g = hsv[..., 1][grass > 0]
    pale = max(80.0, PALE * float(np.median(g[::7]))) if len(g) > 500 else 80.0
    white = ((top > 22) & (hsv[..., 1] < pale) & (inner > 0)).astype(np.uint8)
    if boxes is not None:  # people are white-ish too (France!): blank them out
        for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4) * SCALE:
            white[max(0, int(y1) - 2):int(y2) + 3, max(0, int(x1) - 2):int(x2) + 3] = 0
    # keep thin, long structures: drop small blobs
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, 8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= 12
    return keep[lab]


def line_dist(white):
    """Distance (half-res px) from every pixel to the nearest white pitch marking, and the markings."""
    return cv2.distanceTransform((~white).astype(np.uint8) * 255, cv2.DIST_L2, 3), white


def line_map(img, boxes=None):
    return line_dist(white_map(img, boxes))


def _project(Hinv, pts=SAMPLES):
    p = cv2.perspectiveTransform(pts[None].astype(np.float64), Hinv)[0] * SCALE
    return p


def _residuals(Hinv, dist, region):
    p = _project(Hinv)
    h, w = dist.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    p = p[ok]  # every in-frame sample counts, also over the stands: a wrong perspective puts lines there
    if len(p) == 0:
        return np.zeros(0), 0
    d = cv2.remap(dist, p[:, 0:1].astype(np.float32), p[:, 1:2].astype(np.float32), cv2.INTER_LINEAR).ravel()
    return np.minimum(d, CLIP), len(p)


def _residuals_full(Hinv, dist, region, hidden=CLIP * 0.6):
    """One residual per template sample, in a fixed order (needed by the optimiser)."""
    p = _project(Hinv, FIT_SAMPLES)
    h, w = dist.shape
    out = np.full(len(p), hidden, np.float64)
    ok = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    idx = np.where(ok)[0]
    if len(idx):
        q = p[idx].astype(np.float32)
        out[idx] = np.minimum(cv2.remap(dist, q[:, 0:1], q[:, 1:2], cv2.INTER_LINEAR).ravel(), CLIP)
    return out


def precision(Hinv, white):
    """Share of the detected white-line pixels that lie on the projected template (within 3 px)."""
    h, w = white.shape
    canvas = np.zeros((h, w), np.uint8)
    for pl in TEMPLATE_LINES:
        p = cv2.perspectiveTransform(np.array([pl], np.float64), Hinv)[0] * SCALE
        if not np.all(np.isfinite(p)) or np.abs(p).max() > 1e5:
            continue
        cv2.polylines(canvas, [np.round(p).astype(np.int32)], False, 255, 1)
    n = int(white.sum())
    if n == 0:
        return 0.0, 0
    near = cv2.distanceTransform(255 - canvas, cv2.DIST_L2, 3) <= 3
    return float(near[white].mean()), n


def score(H, dist, white):
    """(mean distance of the projected template lines to real lines in half-res px, share within 2 px,
    number of visible samples, share of detected line pixels explained, detected line pixels).
    H maps image -> pitch."""
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return CLIP, 0.0, 0, 0.0, 0
    d, n = _residuals(Hinv, dist, white)
    if n == 0:
        return CLIP, 0.0, 0, 0.0, 0
    pr, npx = precision(Hinv, white)
    return float(d.mean()), float((d < 2).mean()), n, pr, npx


def line_inside(H, white, lo=64.0, hi=67.2):
    """A real line running just inside the near touchline: (metres of it, where across the pitch). There is no such line
    on a pitch, so the "touchline" of this fit is something else: the edge of the coaches' technical area, 1-3 m out."""
    y, x = np.nonzero(white)
    if not len(x):
        return 0, 0.0
    p = cv2.perspectiveTransform(np.c_[x, y].astype(np.float64)[None] / SCALE, H)[0]
    p = p[(p[:, 0] > 1) & (p[:, 0] < L - 1) & (p[:, 1] > lo - 0.4) & (p[:, 1] < hi + 0.4)]
    best = (0, 0.0)
    for c in np.arange(lo, hi, 0.2):
        n = len(np.unique(np.floor(p[np.abs(p[:, 1] - c) < 0.35][:, 0])))
        if n > best[0]:
            best = (n, float(c))
    return best


INSIDE_M = 12  # metres of line inside the touchline that make a fit impossible (right fits: 0-9, wrong ones: 20+)


def right_touchline(R, dist, white):
    """Checks a result of refine(): as it is, or put right, or None."""
    n, c = line_inside(R[0], white)
    if n < INSIDE_M:
        return R
    Q = refine(np.diag([1.0, W / c, 1.0]) @ R[0], dist, white, iters=3)
    return Q if good(Q[1:]) and line_inside(Q[0], white)[0] < INSIDE_M else None


def quick(H, dist):
    """Only the mean distance of score(): enough to pick which of many earlier views comes closest."""
    try:
        d, n = _residuals(np.linalg.inv(H), dist, None)
    except (np.linalg.LinAlgError, cv2.error):
        return CLIP
    return float(d.mean()) if n >= 120 else CLIP


def refine(H, dist, region, iters=2):
    """Nudge H so the template lines sit on the white lines. Returns (H, mean_px, share_close, n)."""
    from scipy.optimize import least_squares
    Hinv0 = np.linalg.inv(H)
    Hinv0 = Hinv0 / Hinv0[2, 2]
    h, w = dist.shape
    S = np.diag([1 / SCALE, 1 / SCALE, 1.0])
    best = (H,) + score(H, dist, region)
    for _ in range(iters):
        def fun(q):
            D = np.array([[1 + q[0], q[1], q[2] * w], [q[3], 1 + q[4], q[5] * h], [q[6] / w, q[7] / h, 1.0]])
            return _residuals_full(S @ D @ np.linalg.inv(S) @ Hinv0, dist, region)
        def jac(q, step=2e-3):  # fixed absolute steps (scipy's relative steps are 0 at q = 0)
            f0 = fun(q)
            J = np.empty((len(f0), 8))
            for k in range(8):
                e = np.zeros(8); e[k] = step
                J[:, k] = (fun(q + e) - fun(q - e)) / (2 * step)
            return J
        try:
            r = least_squares(fun, np.zeros(8), jac=jac, loss="soft_l1", f_scale=2.0, max_nfev=40,
                              ftol=1e-4, xtol=1e-4, gtol=1e-4)  # a few centimetres on the pitch: far below the line width
        except Exception:
            break
        q = r.x
        D = np.array([[1 + q[0], q[1], q[2] * w], [q[3], 1 + q[4], q[5] * h], [q[6] / w, q[7] / h, 1.0]])
        Hi = S @ D @ np.linalg.inv(S) @ Hinv0
        Hn = np.linalg.inv(Hi)
        sc = score(Hn, dist, region)
        if sc[0] < best[1] and sc[2] >= 0.6 * best[3] and sc[3] >= best[4] - 0.05:
            best = (Hn,) + sc
            Hinv0 = Hi / Hi[2, 2]
        else:
            break
    return best


def good(sc, min_n=120):
    """Is a score from score()/refine() a trustworthy fit? Either the template sits on clear lines, or (worn,
    faint markings) nearly all the line pixels that are visible sit on the template."""
    mean, close, n, prec, npx = sc[:5]
    if n < min_n:
        return False
    # third way: most of a long stretch of template sits on lines, whatever else is white (adverts painted beside the
    # pitch are not on the template). The known look-alikes score 2.5 px and 0.67 at best, so they stay out
    return (mean <= 1.5 and close >= 0.6) or (mean <= 3.5 and close >= 0.5 and prec >= 0.35) or \
        (mean <= 2.3 and close >= 0.72 and n >= 300)

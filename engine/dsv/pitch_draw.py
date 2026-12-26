"""Drawing helpers: pitch lines onto the video, and the radar mini-map."""
import cv2
import numpy as np

from .pitch import to_image
from .pitch_template import L, W, BOX_L, BOX_W, GA_L, GA_W, R


def pitch_lines():
    """List of polylines (in metres) for the standard markings."""
    y0b, y1b, y0g, y1g = (W - BOX_W) / 2, (W + BOX_W) / 2, (W - GA_W) / 2, (W + GA_W) / 2
    lines = [[(0, 0), (L, 0), (L, W), (0, W), (0, 0)], [(L / 2, 0), (L / 2, W)]]
    for x0, s in ((0, 1), (L, -1)):
        lines.append([(x0, y0b), (x0 + s * BOX_L, y0b), (x0 + s * BOX_L, y1b), (x0, y1b)])
        lines.append([(x0, y0g), (x0 + s * GA_L, y0g), (x0 + s * GA_L, y1g), (x0, y1g)])
    t = np.linspace(0, 2 * np.pi, 72)
    lines.append(list(zip(L / 2 + R * np.cos(t), W / 2 + R * np.sin(t))))
    return lines


LINES = pitch_lines()


def draw_lines(img, H, colour=(0, 0, 255)):
    for pl in LINES:
        dense = []
        for a, b in zip(pl, pl[1:]):
            for u in np.linspace(0, 1, 12):
                dense.append((a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])))
        pts = to_image(H, dense)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        cv2.polylines(img, [pts.astype(np.int32).reshape(-1, 1, 2)], False, colour, 2, cv2.LINE_AA)


def radar_base(scale=4, pad=6):
    w, h = int(L * scale) + 2 * pad, int(W * scale) + 2 * pad
    img = np.full((h, w, 3), (60, 120, 60), np.uint8)
    for pl in LINES:
        pts = (np.array(pl) * scale + pad).astype(np.int32)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (235, 235, 235), 1, cv2.LINE_AA)
    return img


def team_links(pts, max_m=25.0):
    """Delaunay links between team-mates (the triangles players form to pass), dropping long ones.
    pts: (n, 2) metres. Returns list of (i, j)."""
    if len(pts) < 3:
        return [(0, 1)] if len(pts) == 2 and np.hypot(*(pts[0] - pts[1])) <= max_m else []
    from scipy.spatial import Delaunay
    try:
        tri = Delaunay(pts)
    except Exception:
        return []
    edges = set()
    for s0, s1, s2 in tri.simplices:
        for i, j in ((s0, s1), (s1, s2), (s0, s2)):
            if np.hypot(*(pts[i] - pts[j])) <= max_m:
                edges.add((min(i, j), max(i, j)))
    return sorted(edges)


def control(players, cell=1.0):
    """Space control (Voronoi): which team's player is nearest to each part of the pitch.
    Returns (grid of 0 = A, 1 = B, -1 = nobody, share of A)."""
    pa = np.array([(x, y) for x, y, t, *_ in players if t == "A" and np.isfinite(x)])
    pb = np.array([(x, y) for x, y, t, *_ in players if t == "B" and np.isfinite(x)])
    gy, gx = np.mgrid[cell / 2:W:cell, cell / 2:L:cell]
    if len(pa) < 3 or len(pb) < 3:
        return np.full(gx.shape, -1), None
    g = np.c_[gx.ravel(), gy.ravel()]
    near = lambda p: (((g[:, None, 0].astype(np.float32) - p[None, :, 0].astype(np.float32)) ** 2
                       + (g[:, None, 1].astype(np.float32) - p[None, :, 1].astype(np.float32)) ** 2).min(axis=1))
    da, db = near(pa), near(pb)
    own = (db < da).astype(int).reshape(gx.shape)
    return own, float((own == 0).mean())


def _visible(col):
    """A colour that stands out on the green radar. Light kits (white) stay as they are; darker kits keep
    their hue but are made bright and saturated; a greyish dark kit (navy in shade) becomes strong blue."""
    h, sat, v = (int(x) for x in cv2.cvtColor(np.uint8([[col]]), cv2.COLOR_BGR2HSV)[0, 0])
    if v >= 190 and sat < 60:
        return tuple(int(c) for c in col)
    if sat < 70:
        return (255, 140, 0)
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, max(sat, 170), 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def unit_lines(xs, n_lines=3):
    """Split outfield players into lines by depth (defence, midfield, attack): the contiguous split of the
    sorted depths with the smallest spread inside each line. Returns index groups, deepest first."""
    order = np.argsort(xs)
    v = np.asarray(xs, float)[order]
    n = len(v)
    k = min(n_lines, max(1, n // 2))
    if k == 1:
        return [list(order)]
    best, cut = None, None
    cuts = [(i, j) for i in range(1, n) for j in range(i + 1, n)] if k == 3 else [(i,) for i in range(1, n)]
    for c in cuts:
        parts = np.split(v, list(c))
        cost = sum(((p - p.mean()) ** 2).sum() for p in parts)
        if best is None or cost < best:
            best, cut = cost, c
    return [list(g) for g in np.split(order, list(cut))]


def _shape(img, players, colours, scale, pad, left_team=None):
    """Each team's formation lines: the back line joined firmly, midfield and attack faintly."""
    for k, tm in enumerate(("A", "B")):
        pts = np.array([(x, y) for x, y, t, *r in players if t == tm and (not r or r[0] != "goalkeeper")
                        and np.isfinite(x) and np.isfinite(y)])
        if len(pts) < 3:
            continue
        col = _visible(colours.get(tm, (200, 200, 200)))
        depth = pts[:, 0] if tm == left_team else (L - pts[:, 0]) if left_team else pts[:, 0]
        groups = unit_lines(depth)
        back, rest = img.copy(), img.copy()
        for gi, g in enumerate(groups):
            g = sorted(g, key=lambda i: pts[i, 1])  # across the pitch, touchline to touchline
            for i, j in zip(g, g[1:]):
                p, q = pts[i] * scale + pad, pts[j] * scale + pad
                cv2.line(back if gi == 0 else rest, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), col,
                         2 if gi == 0 else 1, cv2.LINE_AA)
        # faint, so the dots and the field tilt stay readable: back line a little stronger than the rest
        cv2.addWeighted(back, 0.6, img, 0.4, 0, img)
        cv2.addWeighted(rest, 0.4, img, 0.6, 0, img)
        if len(pts) >= 4:
            w, d = np.ptp(pts[:, 1]), np.ptp(pts[:, 0])
            cv2.putText(img, f"{tm} {w:.0f}x{d:.0f}m", (8 + k * 110, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)


def _territory(img, players, colours, scale, pad, alpha=0.6):
    """Like the reference radars: the whole pitch coloured by which team is nearest (space control)."""
    own, share = control(players)
    if share is None:
        return
    shade = img.copy()
    for k, tm in enumerate(("A", "B")):
        m = cv2.resize((own == k).astype(np.uint8), (int(L * scale), int(W * scale)), interpolation=cv2.INTER_NEAREST)
        region = shade[pad:pad + m.shape[0], pad:pad + m.shape[1]]
        region[m > 0] = _visible(colours.get(tm, (200, 200, 200)))
    cv2.addWeighted(shade, alpha, img, 1 - alpha, 0, img)
    for pl in LINES:  # pitch lines back on top
        pts = (np.array(pl) * scale + pad).astype(np.int32)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (245, 245, 245), 1, cv2.LINE_AA)


def radar(base, players, ball, colours, scale=4, pad=6, trail=None, shape=False, left_team=None, tilt=None,
          territory=True):
    """players: list of (x_m, y_m, team[, role]). ball: (x_m, y_m) or None. trail: recent ball positions (m);
    None entries break the line. shape: each team's formation lines (needs left_team: the team defending the
    left goal). tilt: (A %, B %) field tilt, shown at the top."""
    img = base.copy()
    if territory:
        _territory(img, players, colours, scale, pad)
    # `shape` (formation lines, _shape) is kept for later use but no longer drawn: territory + tilt instead
    if tilt is not None:  # bright bar across the top: share of final-third possession, team colours
        h_bar, x0, x1 = 26, pad, img.shape[1] - pad
        split = x0 + int((x1 - x0) * tilt[0] / 100)
        ca, cb = _visible(colours.get("A", (255, 255, 255))), _visible(colours.get("B", (0, 0, 255)))
        cv2.rectangle(img, (x0, 2), (split, 2 + h_bar), ca, -1)
        cv2.rectangle(img, (split, 2), (x1, 2 + h_bar), cb, -1)
        cv2.rectangle(img, (x0, 2), (x1, 2 + h_bar), (255, 255, 255), 2)
        for txt, x, col in ((f"A {tilt[0]:.0f}%", x0 + 6, ca), (f"B {tilt[1]:.0f}%", x1 - 70, cb)):
            dark = sum(col) > 450
            cv2.putText(img, txt, (x, 2 + h_bar - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 0, 0) if dark else (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "FIELD TILT", ((x0 + x1) // 2 - 48, 2 + h_bar - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, "FIELD TILT", ((x0 + x1) // 2 - 48, 2 + h_bar - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (30, 30, 30), 1, cv2.LINE_AA)
    if trail is not None and len(trail) > 1:
        tp = np.array([t if t is not None else (np.nan, np.nan) for t in trail], float) * scale + pad
        for i in range(1, len(tp)):
            if np.all(np.isfinite(tp[i - 1:i + 1])):
                a = i / len(tp)
                cv2.line(img, tuple(int(v) for v in tp[i - 1]), tuple(int(v) for v in tp[i]),
                         (int(80 + 175 * a), 255, 255), 1, cv2.LINE_AA)
    for x, y, tm, *_ in players:
        if np.isfinite(x) and np.isfinite(y):
            p = (int(x * scale + pad), int(y * scale + pad))
            cv2.circle(img, p, 5, _visible(colours.get(tm, (170, 170, 170))) if tm in ("A", "B") else (170, 170, 170),
                       -1, cv2.LINE_AA)
            cv2.circle(img, p, 5, (255, 255, 255) if sum(_visible(colours.get(tm, (0, 0, 0)))) < 450 else (20, 20, 20),
                       1, cv2.LINE_AA)
    if ball is not None and np.all(np.isfinite(ball)):
        cv2.circle(img, (int(ball[0] * scale + pad), int(ball[1] * scale + pad)), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return img

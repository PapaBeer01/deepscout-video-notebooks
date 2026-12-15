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


def _shape(img, players, colours, scale, pad):
    """Each team's outfield shape: outline of the players, and its width x depth in metres."""
    over = img.copy()
    for k, tm in enumerate(("A", "B")):
        pts = np.array([(x, y) for x, y, t, *r in players if t == tm and (not r or r[0] != "goalkeeper")
                        and np.isfinite(x) and np.isfinite(y)])
        if len(pts) < 4:
            continue
        hull = cv2.convexHull((pts * scale + pad).astype(np.int32))
        col = colours.get(tm, (200, 200, 200))
        if sum(col) < 300:  # dark kits (navy) would vanish on the grass: lighten the outline
            col = tuple(int(min(255, c + 90)) for c in col)
        cv2.fillPoly(over, [hull], col)
        cv2.polylines(img, [hull], True, col, 2, cv2.LINE_AA)
        w, d = np.ptp(pts[:, 1]), np.ptp(pts[:, 0])
        cv2.putText(img, f"{tm} {w:.0f}x{d:.0f}m", (8 + k * 110, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.addWeighted(over, 0.22, img, 0.78, 0, img)


def radar(base, players, ball, colours, scale=4, pad=6, trail=None, shape=False):
    """players: list of (x_m, y_m, team[, role]). ball: (x_m, y_m) or None. trail: recent ball positions (m).
    shape: draw each team's outfield outline (their tactical shape)."""
    img = base.copy()
    if shape:
        _shape(img, players, colours, scale, pad)
    if trail is not None and len(trail) > 1:
        tp = np.array(trail, float) * scale + pad
        for i in range(1, len(tp)):
            if np.all(np.isfinite(tp[i - 1:i + 1])):
                a = i / len(tp)
                cv2.line(img, tuple(int(v) for v in tp[i - 1]), tuple(int(v) for v in tp[i]),
                         (int(80 + 175 * a), 255, 255), 1, cv2.LINE_AA)
    for x, y, tm, *_ in players:
        if np.isfinite(x) and np.isfinite(y):
            p = (int(x * scale + pad), int(y * scale + pad))
            cv2.circle(img, p, 5, colours.get(tm, (170, 170, 170)), -1, cv2.LINE_AA)
            cv2.circle(img, p, 5, (20, 20, 20), 1, cv2.LINE_AA)
    if ball is not None and np.all(np.isfinite(ball)):
        cv2.circle(img, (int(ball[0] * scale + pad), int(ball[1] * scale + pad)), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return img

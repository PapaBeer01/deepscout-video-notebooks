"""Pitch mask, shot type and camera-cut detection (all cheap OpenCV work)."""
import cv2
import numpy as np


def grass_mask(frame, cfg, small=4):
    """Binary mask of grass pixels, computed at 1/small resolution and returned at that size."""
    h, w = frame.shape[:2]
    sm = cv2.resize(frame, (w // small, h // small), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    lo = np.array([cfg.grass_h[0], cfg.grass_s_min, cfg.grass_v_min], np.uint8)
    hi = np.array([cfg.grass_h[1], 255, 255], np.uint8)
    return cv2.inRange(hsv, lo, hi)


def field_region(gmask):
    """Filled outline of the playing surface: the biggest grass area, holes (players, lines) closed."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(gmask, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros_like(gmask)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = (lab == big).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    out = np.zeros_like(gmask)
    cv2.fillPoly(out, [hull], 255)
    return out


class FieldInfo:
    """Per-frame pitch info at full resolution coordinates."""

    def __init__(self, frame, cfg, small=4):
        self.small = small
        self.grass = grass_mask(frame, cfg, small)
        self.region = field_region(self.grass)
        self.field_frac = float(self.region.mean() / 255.0)

    def grass_frac(self, x1, y1, x2, y2):
        """Share of grass pixels inside a full-resolution box."""
        s = self.small
        h, w = self.grass.shape
        a, b = max(0, int(x1 / s)), min(w, int(x2 / s) + 1)
        c, d = max(0, int(y1 / s)), min(h, int(y2 / s) + 1)
        if a >= b or c >= d:
            return 0.0
        return float((self.grass[c:d, a:b] > 0).mean())

    def on_field(self, x, y, margin=0):
        s = self.small
        h, w = self.region.shape
        xi, yi = int(x / s), int(y / s)
        if margin:
            r = max(1, margin // s)
            ys, xs = slice(max(0, yi - r), min(h, yi + r + 1)), slice(max(0, xi - r), min(w, xi + r + 1))
            return bool(self.region[ys, xs].any())
        return 0 <= xi < w and 0 <= yi < h and self.region[yi, xi] > 0


def colour_hist(frame):
    hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def is_cut(prev_hist, hist, cfg):
    if prev_hist is None:
        return False
    return cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < cfg.cut_threshold

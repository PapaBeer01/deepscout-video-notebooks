"""Player tracker with camera-motion compensation.

Between two detection frames the camera may pan and zoom more than a player's own width, which breaks
box-overlap trackers. So we first measure the camera's movement from background points (stands,
boards, pitch markings) and move every track by it, then match players by foot position, box size and
shirt colour with the Hungarian method.
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


class CameraMotion:
    """Estimates the 2x3 similarity transform from the previous frame to the current one."""

    def __init__(self, scale=0.5):
        self.s = scale
        self.prev = None

    def __call__(self, frame, boxes):
        g = cv2.cvtColor(cv2.resize(frame, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        ok = False
        if self.prev is not None:
            mask = np.full(self.prev[0].shape, 255, np.uint8)
            for b in self.prev[1]:  # ignore points on players, they move by themselves
                x1, y1, x2, y2 = (b * self.s).astype(int)
                mask[max(0, y1 - 2):y2 + 2, max(0, x1 - 2):x2 + 2] = 0
            p0 = cv2.goodFeaturesToTrack(self.prev[0], 400, 0.01, 8, mask=mask)
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev[0], g, p0, None, winSize=(21, 21), maxLevel=4)
                good = st.flatten() == 1
                if good.sum() >= 10:
                    A, inl = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                    if A is not None and inl is not None and inl.sum() >= 8:
                        A[:, 2] /= self.s  # back to full-resolution pixels
                        M, ok = A, True
        self.prev = (g, boxes)
        return M, ok

    def reset(self):
        self.prev = None


def _apply(M, pts):
    return pts @ M[:, :2].T + M[:, 2]


class Track:
    __slots__ = ("id", "box", "vel", "miss", "hits", "feat")

    def __init__(self, tid, box, feat):
        self.id, self.box, self.vel, self.miss, self.hits, self.feat = tid, box.astype(float), np.zeros(2), 0, 1, feat


class Tracker:
    def __init__(self, max_miss=10, gate=1.1):
        self.tracks, self.next_id, self.max_miss, self.gate = [], 1, max_miss, gate

    def update(self, M, boxes, confs, feats):
        """M: camera transform since the last call. Returns list of (track_id, box, conf)."""
        sc = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
        # move tracks with the camera, then by their own velocity
        pred = []
        for t in self.tracks:
            foot = np.array([[(t.box[0] + t.box[2]) / 2, t.box[3]]])
            f2 = _apply(M, foot)[0] + t.vel
            w, h = (t.box[2] - t.box[0]) * sc, (t.box[3] - t.box[1]) * sc
            pred.append(np.array([f2[0] - w / 2, f2[1] - h, f2[0] + w / 2, f2[1]]))
        out = []
        matched_t, matched_d = set(), set()
        if self.tracks and len(boxes):
            C = np.full((len(self.tracks), len(boxes)), 1e3)
            dfoot = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
            dh = boxes[:, 3] - boxes[:, 1]
            for i, (t, p) in enumerate(zip(self.tracks, pred)):
                ph = p[3] - p[1]
                pf = np.array([(p[0] + p[2]) / 2, p[3]])
                dist = np.hypot(*(dfoot - pf).T) / max(ph, 1)
                size = np.abs(np.log(np.maximum(dh, 1) / max(ph, 1)))
                col = np.array([np.linalg.norm(f - t.feat) / 40 if (f is not None and t.feat is not None) else 0.3 for f in feats])
                gate = self.gate * (1 + 0.25 * t.miss)
                c = dist + 0.8 * size + 0.6 * np.minimum(col, 1.5)
                # a clearly different shirt (e.g. referee vs player) is never the same person
                C[i] = np.where((dist < gate) & (size < 0.7) & (col < 1.2), c, 1e3)
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] >= 1e3:
                    continue
                t = self.tracks[i]
                pf = np.array([(pred[i][0] + pred[i][2]) / 2, pred[i][3]])
                nf = dfoot[j]
                t.vel = 0.5 * t.vel + 0.5 * (nf - (pf - t.vel))
                t.box, t.miss, t.hits = boxes[j].astype(float), 0, t.hits + 1
                if feats[j] is not None:
                    t.feat = feats[j] if t.feat is None else 0.85 * t.feat + 0.15 * feats[j]
                matched_t.add(i)
                matched_d.add(j)
                out.append((t.id, boxes[j], confs[j], j))
        alive = []
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.miss += 1
                t.box, t.vel = pred[i], t.vel * 0.5
            if t.miss <= self.max_miss:
                alive.append(t)
        self.tracks = alive
        for j in range(len(boxes)):
            if j not in matched_d and confs[j] >= 0.3:
                t = Track(self.next_id, boxes[j], feats[j])
                self.next_id += 1
                self.tracks.append(t)
                out.append((t.id, boxes[j], confs[j], j))
        return out

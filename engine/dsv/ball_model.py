"""Dedicated ball detector (Roboflow's football-ball-detection YOLO, github.com/roboflow/sports).

It adds strong ball candidates to the blob search in ball.candidates, so the ball path solver has
better evidence. Installed by analyse.py with --ball-model WEIGHTS; nothing else changes.
"""
import numpy as np

from . import ball as ballmod


class BallModel:
    def __init__(self, weights, imgsz=1280, conf=0.2, every=1, tile=0):
        from ultralytics import YOLO
        import torch
        self.model = YOLO(str(weights))
        self.imgsz, self.conf, self.every = imgsz, conf, max(1, int(every))
        self.half = bool(torch.cuda.is_available())
        self.n = 0
        self.tile = int(tile)  # 640 = cut the frame into 640 px tiles at full size (the ball stays 6-11 px, not 4-7)

    def __call__(self, frame):
        self.n += 1
        if (self.n - 1) % self.every:
            return np.zeros((0, 4)), np.zeros(0)
        if self.tile:
            return self._tiled(frame)
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, half=self.half, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()


    def _tiled(self, frame, overlap=64):
        T = self.tile
        h, w = frame.shape[:2]
        ys = np.unique(np.linspace(0, max(0, h - T), int(np.ceil((h - overlap) / (T - overlap)))).astype(int))
        xs = np.unique(np.linspace(0, max(0, w - T), int(np.ceil((w - overlap) / (T - overlap)))).astype(int))
        at = [(x, y) for y in ys for x in xs]
        res = self.model.predict([frame[y:y + T, x:x + T] for x, y in at], imgsz=T, conf=self.conf, half=self.half,
                                 batch=16, verbose=False)
        bb, cc = [], []
        for (x, y), r in zip(at, res):
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                b = b + np.array([x, y, x, y])
                m = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
                if all(np.hypot((q[0] + q[2]) / 2 - m[0], (q[1] + q[3]) / 2 - m[1]) > 6 for q in bb):  # tiles overlap
                    bb.append(b)
                    cc.append(c)
        return np.array(bb).reshape(-1, 4), np.array(cc)


def install(weights, log=print, **kw):
    """Wrap ball.candidates so every analysed frame also gets the ball model's detections."""
    bm = BallModel(weights, **kw)
    orig = ballmod.candidates

    def candidates(frame, field, cfg, pboxes, yolo_balls=None, yolo_conf=None, k=10):
        out = orig(frame, field, cfg, pboxes, yolo_balls, yolo_conf, k=k)
        boxes, conf = bm(frame)
        hfun = ballmod.height_model(pboxes)
        for b, c in zip(boxes, conf):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if field.on_field(cx, cy, margin=12):
                out.append((float(cx), float(cy), float(0.85 + 0.5 * c), hfun(cy)))  # above any blob score
        out.sort(key=lambda t: -t[2])
        return out[:k]

    ballmod.candidates = candidates
    log(f"ball model on: {weights} (every {bm.every} analysed frame(s))")
    return bm

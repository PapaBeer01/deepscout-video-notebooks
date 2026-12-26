"""Player and ball detection with YOLO, optionally through OpenVINO and in tiles."""
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

PERSON, BALL = 0, 32


def load_model(cfg, tile_shape=None):
    """Load YOLO; with cfg.openvino, export once to an OpenVINO folder next to the .pt and reuse it."""
    pt = Path(cfg.model)
    if not cfg.openvino:
        return YOLO(str(pt))
    ov_dir = pt.with_name(f"{pt.stem}_{cfg.imgsz}_openvino_model")
    if not ov_dir.exists():
        exported = YOLO(str(pt)).export(format="openvino", imgsz=cfg.imgsz, half=False, dynamic=False)
        Path(exported).rename(ov_dir)
    return YOLO(str(ov_dir), task="detect")


def _nms(boxes, scores, iou=0.5):
    if len(boxes) == 0:
        return []
    idx = cv2.dnn.NMSBoxes([[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes],
                           [float(s) for s in scores], 0.0, iou)
    return np.array(idx).flatten().tolist()


class Detector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = load_model(cfg)
        names = {int(k): str(v).lower() for k, v in self.model.names.items()}
        self.names = names
        self.last_extras = []
        self.predict_kw = {}  # which graphics card, half precision (set by fast.py)
        self.custom = "player" in names.values()  # our trained model: ball/goalkeeper/player/referee
        if self.custom:
            from .rf_detect import role_of
            self.role = {k: role_of(v) for k, v in names.items()}

    def __call__(self, frame):
        """Returns (person_boxes Nx4, person_conf N, ball_boxes Mx4, ball_conf M) in frame pixels."""
        cfg = self.cfg
        h, w = frame.shape[:2]
        if cfg.tiles <= 1:
            crops = [(0, frame)]
        else:
            ov = int(w * 0.06)
            tw = w // cfg.tiles + ov
            xs = np.linspace(0, w - tw, cfg.tiles).astype(int)
            crops = [(int(x), frame[:, x:x + tw]) for x in xs]
        pb, pc, bb, bc, rl = [], [], [], [], []
        self.last_extras = []  # scoreboard, goalposts, name captions: kept for Stage 3
        for x0, img in crops:
            r = self.model.predict(img, imgsz=cfg.imgsz, conf=min(cfg.conf, 0.1),
                                   classes=None if self.custom else [PERSON, BALL], verbose=False, **self.predict_kw)[0]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            xyxy[:, [0, 2]] += x0
            cls = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            for b, c, s in zip(xyxy, cls, cf):
                role = self.role[c] if self.custom else ("player" if c == PERSON else "ball")
                if role == "ignore":  # scoreboard, goalposts, unnamed classes: not players
                    if s >= 0.3:
                        self.last_extras.append((self.names[c], *[float(v) for v in b], float(s)))
                    continue
                if role == "ball":
                    bb.append(b); bc.append(s)
                elif s >= cfg.conf:
                    pb.append(b); pc.append(s); rl.append(role)
        pb, pc = np.array(pb).reshape(-1, 4), np.array(pc)
        if cfg.tiles > 1 and len(pb):
            keep = _nms(pb, pc)
            pb, pc, rl = pb[keep], pc[keep], [rl[i] for i in keep]
        self.last_roles = list(rl)
        return pb, pc, np.array(bb).reshape(-1, 4), np.array(bc)


def make_detector(cfg):
    if cfg.detector.startswith("roboflow"):
        from .rf_detect import RoboflowDetector
        return RoboflowDetector(cfg, cfg.rf_model, cfg.detector)
    return Detector(cfg)

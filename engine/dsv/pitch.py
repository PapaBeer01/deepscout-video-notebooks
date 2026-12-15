"""Screen -> pitch (metres) conversion for every frame.

Pitch points (from the Roboflow pitch model, or marked by hand) give a homography on "anchor" frames.
Between anchors, the camera movement measured in Stage 1 (camera.csv) carries it along, so the model
only has to run every couple of seconds. A new anchor replaces the carried estimate.
"""
import csv
import json
import os

import cv2
import numpy as np

from .pitch_template import POINTS, L, W


def fit(points):
    """points: {kp_index: (x, y)} in image pixels. Returns (H image->pitch, error_m, n_inliers) or None."""
    if len(points) < 4:
        return None
    idx = sorted(points)
    img = np.array([points[i] for i in idx], np.float64)
    tpl = POINTS[idx]
    if np.linalg.matrix_rank(np.c_[tpl, np.ones(len(tpl))]) < 3:  # all on one line: useless
        return None
    H, mask = cv2.findHomography(img, tpl, cv2.RANSAC if len(idx) > 4 else 0, 1.5)
    if H is None:
        return None
    m = mask.ravel().astype(bool) if mask is not None else np.ones(len(idx), bool)
    if m.sum() < 4:
        return None
    pr = cv2.perspectiveTransform(img[None], H)[0]
    err = float(np.median(np.hypot(*(pr[m] - tpl[m]).T)))
    if not sane(H):
        return None
    return H, err, int(m.sum())


def view_ok(H, w=1280, h=720):
    """The lower part of the picture must map to a real patch of pitch: not flipped, not squashed to a line."""
    q = np.array([[[0.1 * w, 0.5 * h], [0.9 * w, 0.5 * h], [0.9 * w, 0.95 * h], [0.1 * w, 0.95 * h]]], np.float64)
    try:
        m = cv2.perspectiveTransform(q, np.asarray(H, np.float64))[0]
    except cv2.error:
        return False
    if not np.all(np.isfinite(m)):
        return False
    x, y = m[:, 0], m[:, 1]
    area = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    sides = np.linalg.norm(m - np.roll(m, -1, axis=0), axis=1)
    return bool(30 < abs(area) < 1.5 * L * W and sides.min() > 3 and sides.max() < 2.5 * L)


def sane(H, w=1920, h=1080):
    """Reject homographies that flip or blow up the view."""
    c = cv2.perspectiveTransform(np.array([[[w / 2, h / 2]]], np.float64), H)[0, 0]
    return bool(np.all(np.isfinite(H)) and -60 < c[0] < L + 60 and -60 < c[1] < W + 60)


def to_pitch(H, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    if H is None or len(pts) == 0:
        return np.full((len(pts), 2), np.nan)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def to_image(H, pts):
    return to_pitch(np.linalg.inv(H), pts)


# ---------- where pitch points come from ----------

class ManualPoints:
    """JSON: [{"time_s": 64.93, "points": {"8": [598, 308], ...}}, ...] (hand-marked or from a click tool)."""

    def __init__(self, path):
        self.items = json.load(open(path))

    def anchors(self, video, fps):
        out = {}
        for it in self.items:
            pts = {int(k): tuple(v) for k, v in it["points"].items()}
            if it.get("circle"):
                pts["circle"] = it["circle"]
            out[int(round(it["time_s"] * fps))] = pts
        return out


class RoboflowPitch:
    """Runs the Roboflow pitch keypoint model on your PC (free) every `every_s` seconds of wide play."""

    def __init__(self, model_id, every_s=2.0, min_conf=0.5, log=print):
        key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        if not key:
            raise SystemExit('Set your key first:  setx ROBOFLOW_API_KEY "your-key"  then reopen PowerShell')
        self.every_s, self.min_conf, self.model_id = every_s, min_conf, model_id
        self.model = self.client = None
        try:  # on your PC, free
            from inference import get_model
            self.model = get_model(model_id=model_id, api_key=key)
        except Exception as e:  # some model types can't run locally yet: use Roboflow's cloud
            log(f"pitch model can't run on this PC ({type(e).__name__}); using Roboflow's cloud "
                f"(one frame every {every_s:g} s, a tiny amount of credits, needs internet)")
            from inference_sdk import InferenceConfiguration, InferenceHTTPClient
            self.client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=key).configure(
                InferenceConfiguration(api_key_transport="header"))

    def points(self, frame):
        if self.model is not None:
            res = self.model.infer(frame)
        else:
            res = None
            for attempt in range(3):
                try:
                    res = self.client.infer(frame, model_id=self.model_id)
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"  pitch model call failed: {e}")
                        return {}
        res = res[0] if isinstance(res, list) else res
        preds = res["predictions"] if isinstance(res, dict) else res.predictions
        best = {}
        for p in preds:
            kps = p["keypoints"] if isinstance(p, dict) else p.keypoints
            for i, kp in enumerate(kps or []):
                g = (lambda k, d=None: kp.get(k, d)) if isinstance(kp, dict) else (lambda k, d=None: getattr(kp, k, d))
                kid, c = int(g("class_id", i)), float(g("confidence", 1.0))
                if c >= self.min_conf and (kid not in best or c > best[kid][2]):
                    best[kid] = (float(g("x")), float(g("y")), c)
        return {k: v[:2] for k, v in best.items()}

    def anchors(self, video, fps, wanted_frames, log=print):
        """Run the model on a subset of frames (every_s apart, wide shots only)."""
        cap = cv2.VideoCapture(str(video))
        out, last_t = {}, -1e9
        for f in wanted_frames:
            if f / fps - last_t < self.every_s:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            pts = self.points(img)
            if len(pts) >= 4:
                out[f] = pts
            last_t = f / fps
            n_done = getattr(self, "_n", 0) + 1
            self._n = n_done
            if n_done % 25 == 0:
                log(f"  pitch model: {n_done} frames checked, {len(out)} with enough points")
        log(f"pitch model: {len(out)} anchor frames")
        return out


class YoloPitch:
    """Our own pitch keypoint model (Ultralytics YOLO pose, trained on the football-field dataset).
    Runs locally: free, offline, fast on a GPU. Same 28-point layout as the Roboflow model."""

    def __init__(self, weights, every_s=2.0, min_conf=0.5, imgsz=640):
        from ultralytics import YOLO
        self.model, self.every_s, self.min_conf, self.imgsz = YOLO(str(weights)), every_s, min_conf, imgsz

    def points(self, frame):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=0.25, verbose=False)[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return {}
        i = int(r.boxes.conf.argmax()) if r.boxes is not None and len(r.boxes) else 0
        xy = r.keypoints.xy[i].cpu().numpy()
        cf = r.keypoints.conf[i].cpu().numpy() if r.keypoints.conf is not None else np.ones(len(xy))
        return {k: (float(x), float(y)) for k, ((x, y), c) in enumerate(zip(xy, cf)) if c >= self.min_conf and x > 0 and y > 0}

    anchors = RoboflowPitch.anchors


# ---------- one homography per analysed frame ----------

def build(ball_frames, segments, camera, anchors, log=print):
    """ball_frames: sorted frame numbers analysed in Stage 1. segments: {frame: seg}. camera: {frame: 3x3 M
    (previous analysed frame -> this frame)}. anchors: {frame: {kp: (x, y)}}.
    Returns {frame: (H, source, err_m)} where source is 'anchor' or 'carried'."""
    fits = {}
    for f, pts in anchors.items():
        circ = pts.pop("circle", None) if isinstance(pts, dict) else None
        r = fit_with_circle(pts, circ) if circ else fit(pts)
        if r:
            fits[f] = r
    out = {}
    frames = sorted(ball_frames)
    # anchors are only usable on analysed frames: snap each to the nearest analysed frame
    arr = np.array(frames)
    snapped = {}
    for f, r in fits.items():
        j = int(np.argmin(np.abs(arr - f)))
        snapped[frames[j]] = r
    bad = [f for f, r in snapped.items() if not view_ok(r[0])]
    for f in bad:  # a squashed or flipped fit would drag the frames around it with it
        del snapped[f]
    out = carry(frames, segments, camera, snapped)
    log(f"pitch: {len(snapped)} anchors ({len(bad)} rejected), {len(out)} of {len(frames)} frames mapped")
    return out


_GRID = np.array([[[x, y] for x in np.linspace(0, 1280, 5) for y in np.linspace(250, 720, 4)]], np.float64)


def carry(frames, segments, camera, snapped):
    """snapped: {frame: (H, err, ...)} anchors. Returns {frame: (H, source, err)}."""
    out = {}
    # carry each anchor forwards and backwards through the camera motion, then blend the two carries by
    # distance to each anchor: no jump when the next anchor arrives (the radar no longer wobbles)
    fwd, bwd = {}, {}
    H, seg_prev, age = None, None, 0
    for f in frames:
        seg = segments.get(f)
        if seg != seg_prev:
            H, age = None, 0
        if f in snapped:
            H, age = snapped[f][0], 0
        elif H is not None:
            H = H @ np.linalg.inv(camera.get(f, np.eye(3)))
            age += 1
            fwd[f] = (H, age)
        seg_prev = seg
    H, seg_prev, age = None, None, 0
    for i in range(len(frames) - 1, -1, -1):
        f = frames[i]
        seg = segments.get(f)
        if seg != seg_prev:
            H, age = None, 0
        if f in snapped:
            H, age = snapped[f][0], 0
        elif H is not None and i + 1 < len(frames):
            H = H @ camera.get(frames[i + 1], np.eye(3))  # this frame -> next frame
            age += 1
            bwd[f] = (H, age)
        seg_prev = seg
    for f in frames:
        if f in snapped:
            out[f] = (snapped[f][0], "anchor", snapped[f][1])
        elif f in fwd and f in bwd:
            (Hf, af), (Hb, ab) = fwd[f], bwd[f]
            w = af / (af + ab)
            pf, pb = cv2.perspectiveTransform(_GRID, Hf), cv2.perspectiveTransform(_GRID, Hb)
            Hm, _ = cv2.findHomography(_GRID, (1 - w) * pf + w * pb)  # blend where things land, not the matrices
            out[f] = (Hm if Hm is not None else (Hf if w < 0.5 else Hb), "blended", None)
        elif f in fwd or f in bwd:
            out[f] = ((fwd.get(f) or bwd.get(f))[0], "carried", None)
    return out


def load_camera(path):
    cam, seg = {}, {}
    for r in csv.DictReader(open(path)):
        f = int(r["frame"])
        cam[f] = np.array([[float(r["a11"]), float(r["a12"]), float(r["tx"])],
                           [float(r["a21"]), float(r["a22"]), float(r["ty"])], [0, 0, 1]])
        seg[f] = r["segment"]
    return cam, seg


def camera_homographies(video, frames, segments, boxes_at=None, scale=0.5, log=print):
    """Frame-to-frame camera motion as full homographies (handles the perspective change of a pan).
    frames: analysed frame numbers in order. Returns {frame: 3x3 (previous analysed frame -> this frame)}."""
    cap = cv2.VideoCapture(str(video))
    out, prev, prev_seg = {}, None, None
    want = set(frames)
    fi = frames[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    last = frames[-1]
    while fi <= last:
        if not cap.grab():
            break
        if fi not in want:
            fi += 1
            continue
        _, img = cap.retrieve()
        g = cv2.cvtColor(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        seg = segments.get(fi)
        H = np.eye(3)
        if prev is not None and seg == prev_seg:
            mask = np.full(prev.shape, 255, np.uint8)
            for b in (boxes_at(fi) if boxes_at else []):
                x1, y1, x2, y2 = (np.asarray(b) * scale).astype(int)
                mask[max(0, y1 - 2):y2 + 2, max(0, x1 - 2):x2 + 2] = 0
            p0 = cv2.goodFeaturesToTrack(prev, 500, 0.01, 8, mask=mask)
            if p0 is not None and len(p0) >= 15:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(21, 21), maxLevel=4)
                ok = st.ravel() == 1
                if ok.sum() >= 12:
                    Hs, inl = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 2.0)
                    if Hs is not None and inl is not None and inl.sum() >= 10:
                        S = np.diag([scale, scale, 1.0])
                        H = np.linalg.inv(S) @ Hs @ S
        out[fi] = H
        prev, prev_seg = g, seg
        fi += 1
    log(f"camera: {len(out)} frame-to-frame homographies")
    return out


def fit_with_circle(points, circle_pts):
    """Like fit(), but also uses points anywhere on the centre circle (no need to know which).
    Handy when only the halfway line and centre circle are in view (their marked points are all on
    one line). Returns (H image->pitch, error_m, n) or None."""
    from scipy.optimize import least_squares
    from .pitch_template import R as CR
    cp = np.asarray(circle_pts, np.float64)
    if len(cp) < 5 or len(points) < 2:
        return None
    (ex, ey), (ma, mi), ang = cv2.fitEllipse(cp.astype(np.float32))
    t = np.deg2rad(ang)
    # image ends of the ellipse's horizontal-ish axis = circle's left/right extremes (approximately)
    a = max(ma, mi) / 2
    ax = np.array([np.cos(t), np.sin(t)]) if ma >= mi else np.array([-np.sin(t), np.cos(t)])
    if abs(ax[0]) < abs(ax[1]):
        ax = np.array([ax[1], -ax[0]])
    left, right = np.array([ex, ey]) - a * ax, np.array([ex, ey]) + a * ax
    if left[0] > right[0]:
        left, right = right, left
    idx = sorted(points)
    img0 = np.array([points[i] for i in idx] + [left, right, (ex, ey)], np.float64)
    tpl0 = np.vstack([POINTS[idx], [[L / 2 - CR, W / 2], [L / 2 + CR, W / 2], [L / 2, W / 2]]])
    H0, _ = cv2.findHomography(img0, tpl0, 0)
    if H0 is None:
        return None
    kimg = np.array([points[i] for i in idx], np.float64)
    ktpl = POINTS[idx]

    def res(h):
        Hh = np.append(h, 1.0).reshape(3, 3)
        a1 = cv2.perspectiveTransform(kimg[None], Hh)[0] - ktpl
        c = cv2.perspectiveTransform(cp[None], Hh)[0]
        a2 = np.hypot(c[:, 0] - L / 2, c[:, 1] - W / 2) - CR
        return np.r_[a1.ravel() * 2.0, a2]
    h0 = (H0 / H0[2, 2]).ravel()[:8]
    r = least_squares(res, h0, loss="soft_l1", f_scale=0.5)
    H = np.append(r.x, 1.0).reshape(3, 3)
    if not sane(H):
        return None
    return H, float(np.median(np.abs(res(r.x)))), len(idx) + len(cp)

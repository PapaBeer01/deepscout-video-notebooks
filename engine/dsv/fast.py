"""Fast stage 1: the video is read ONCE, by several processes at a time.

What it changes against pipeline.pass1 (the results are meant to be the same, the waiting is not):
  - the match is cut into equal chunks; each process reads its own chunk and uses its own graphics card in turn
  - the camera's movement is measured once: the same points give the tracker's transform AND the full homography
    that stage 2 used to measure again in a second reading of the video
  - the white pitch lines needed by pitch_track are saved during the same reading (no third reading)
  - the ball model looks at the tiles near the balls it saw last, and at the whole picture every `ball_scan`-th time
  - ball-coloured spots are searched as before, but not over the stands

Joins between chunks: a chunk starts one analysed frame early, only to measure the camera, so the pitch mapping
runs straight through. Player tracks do end at a join; identity.py links them like any other broken track.
"""
import multiprocessing as mp
import os
import pickle
import queue
import time
import traceback
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

SCALE = 0.5


# ---------- camera: one measurement, two answers ----------

class Camera:
    """Previous analysed frame -> this frame, as (2x3 similarity for the tracker, 3x3 homography for the pitch)."""

    def __init__(self):
        self.prev = None

    def __call__(self, frame, boxes):
        g = cv2.cvtColor(cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        M, H, ok = np.array([[1, 0, 0], [0, 1, 0]], np.float64), np.eye(3), False
        if self.prev is not None:
            mask = np.full(g.shape, 255, np.uint8)
            for b in self.prev[1]:  # people move by themselves
                x1, y1, x2, y2 = (np.asarray(b) * SCALE).astype(int)
                mask[max(0, y1 - 2):y2 + 2, max(0, x1 - 2):x2 + 2] = 0
            p0 = cv2.goodFeaturesToTrack(self.prev[0], 500, 0.01, 8, mask=mask)
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev[0], g, p0, None, winSize=(21, 21), maxLevel=4)
                good = st.ravel() == 1
                if good.sum() >= 10:
                    A, inl = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                    if A is not None and inl is not None and inl.sum() >= 8:
                        A[:, 2] /= SCALE
                        M, ok = A, True
                if good.sum() >= 12:
                    Hs, inl = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 2.0)
                    if Hs is not None and inl is not None and inl.sum() >= 10:
                        S = np.diag([SCALE, SCALE, 1.0])
                        H = np.linalg.inv(S) @ Hs @ S
        self.prev = (g, boxes)
        return M, H, ok

    def reset(self):
        self.prev = None


# ---------- ball model: look where the ball was, scan everything now and then ----------

class BallFinder:
    """YOLO ball model at full picture size (the ball is only 6-11 px wide).

    Every `scan`-th call looks at the whole picture in 640 px tiles. The calls in between look only at a small window
    around every ball seen lately: spots are kept for `memory` calls after they were last seen, also faint ones
    (conf >= `low`), because a ball that is hidden or blurred for a moment is usually still there. When there is no spot
    at all the whole picture is searched. What comes back is only what the model is sure of (conf >= `conf`)."""

    def __init__(self, weights, tile=640, every=2, scan=3, window=384, conf=0.2, low=0.1, memory=4, most=6, device=None, model=None):
        if model is None:
            from ultralytics import YOLO
            model = YOLO(str(weights))
        import torch
        self.torch, self.model, self.device = torch, model, device
        self.half = bool(device) and torch.cuda.is_available()
        self.T, self.every, self.scan, self.win = tile, max(1, every), max(1, scan), window
        self.conf, self.low, self.memory, self.most = conf, low, memory, most
        self.n = self.calls = 0
        self.work = 0.0  # in 640 px tiles
        self.forget()

    def forget(self):
        self.since, self.spots, self.age, self.sure = 10 ** 9, np.zeros((0, 2)), np.zeros(0, int), np.zeros(0)

    @staticmethod
    def grid(w, h, T, overlap=64):
        ys = np.unique(np.linspace(0, max(0, h - T), int(np.ceil((h - overlap) / (T - overlap)))).astype(int))
        xs = np.unique(np.linspace(0, max(0, w - T), int(np.ceil((w - overlap) / (T - overlap)))).astype(int))
        return [(int(x), int(y)) for y in ys for x in xs]

    def windows(self, w, h):
        """Small windows that hold every spot well inside (or at the picture's edge)."""
        q, out = self.win, []
        for x, y in self.spots:
            if any(a + q // 4 <= x <= a + 3 * q // 4 and b + q // 4 <= y <= b + 3 * q // 4 for a, b in out):
                continue
            out.append((int(np.clip(x - q / 2, 0, max(0, w - q))), int(np.clip(y - q / 2, 0, max(0, h - q)))))
        return sorted(set(out))

    def move(self, M):
        """Camera moved: the remembered spots move with it (called on every analysed frame)."""
        if len(self.spots):
            self.spots = self.spots @ M[:, :2].T + M[:, 2]

    def due(self):
        self.n += 1
        return (self.n - 1) % self.every == 0

    def look(self, frame, at, size):
        """The model on square cut-outs. Returns [(x1, y1, x2, y2, conf)] in frame pixels, doubles removed."""
        ys, xs = [y for _, y in at], [x for x, _ in at]
        y0, y1, x0, x1 = min(ys), max(ys) + size, min(xs), max(xs) + size
        # one trip to the graphics card with the area that is needed; the pieces are cut out there
        t = self.torch.from_numpy(np.ascontiguousarray(frame[y0:y1, x0:x1, ::-1]))
        if self.device:
            t = t.to(self.device)
        t = t.permute(2, 0, 1)
        x = self.torch.stack([t[:, y - y0:y - y0 + size, xx - x0:xx - x0 + size] for xx, y in at]).float().div_(255)
        kw = dict(device=self.device) if self.device else {}
        res = self.model.predict(x, imgsz=size, conf=self.low, half=self.half, verbose=False, **kw)
        got = []
        for (xx, y), r in zip(at, res):
            if r.boxes is not None and len(r.boxes):
                got += [(*(b + np.array([xx, y, xx, y])), float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        got.sort(key=lambda b: -b[4])
        out = []
        for b in got:  # cut-outs overlap: keep the surer one of two that are the same ball
            if all(np.hypot((b[0] + b[2] - q[0] - q[2]) / 2, (b[1] + b[3] - q[1] - q[3]) / 2) > 6 for q in out):
                out.append(b)
        return out

    def __call__(self, frame, field=None):
        h, w = frame.shape[:2]
        size = self.win
        at = [] if self.since >= self.scan - 1 else self.windows(w, h)
        if not at or len(at) * self.win ** 2 >= 8 * self.T ** 2 or min(h, w) < self.win:
            size, self.since = self.T, 0
            at = self.grid(w, h, self.T)
            if field is not None:  # a tile with no pitch in it can't hold the ball
                s = field.small
                at = [(x, y) for x, y in at if field.region[y // s:(y + size) // s, x // s:(x + size) // s].any()]
        else:
            self.since += 1
        self.calls += 1
        self.work += len(at) * (size / 640) ** 2
        got = self.look(frame, at, size) if at else []
        self.remember(got, field)
        got = [b for b in got if b[4] >= self.conf]
        return np.array([b[:4] for b in got]).reshape(-1, 4), np.array([b[4] for b in got])

    def remember(self, got, field):
        new = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0, b[4]) for b in got]
        new = [p for p in new if field is None or field.on_field(p[0], p[1], margin=12)]
        for (x, y), age, c in zip(self.spots, self.age, self.sure):
            if age < self.memory and all(np.hypot(x - q[0], y - q[1]) > 60 for q in new):
                new.append((x, y, age + 1, c))
        new = sorted(new, key=lambda p: (p[2], -p[3]))[:self.most]
        self.spots = np.array([p[:2] for p in new], float).reshape(-1, 2)
        self.age, self.sure = np.array([p[2] for p in new], int), np.array([p[3] for p in new], float)


# ---------- ball-coloured spots, same rules as ball.candidates, on a window ----------

def blobs(frame, field, cfg, pboxes):
    """ball.candidates on the part of the frame that holds the pitch: same rules, less picture."""
    from . import ball
    h, w = frame.shape[:2]
    s = field.small
    ys, xs = np.where(field.region.any(1))[0], np.where(field.region.any(0))[0]
    if not len(ys):
        return []
    a = [max(0, xs[0] * s - 24), max(0, ys[0] * s - 24), min(w, (xs[-1] + 1) * s + 24), min(h, (ys[-1] + 1) * s + 24)]
    x0, y0 = a[0] // s * s, a[1] // s * s
    x1, y1 = a[2] // s * s, a[3] // s * s
    if x1 - x0 < 32 or y1 - y0 < 32:
        return []

    class F:  # the same field, seen through the window
        region = field.region[y0 // s:y1 // s, x0 // s:x1 // s]
        on_field = staticmethod(lambda x, y, margin=0: field.on_field(x + x0, y + y0, margin))
    pb = pboxes - np.array([x0, y0, x0, y0]) if len(pboxes) else pboxes
    return [(x + x0, y + y0, c, ph) for x, y, c, ph in ball.candidates(frame[y0:y1, x0:x1], F, cfg, pb)]


# ---------- one chunk ----------

def _chunk(k, video, out, cfg, a, b, f1, fps, bstep, dstep, opt, q):
    """Reads frames a..b. Leaves out/part_k.pkl."""
    try:
        cv2.setNumThreads(int(opt.get("cv_threads", 1)))
        import torch
        ng = torch.cuda.device_count()
        dev = f"cuda:{k % ng}" if ng else None
        if not ng:
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // opt["workers"]))
        from .detect import make_detector
        from .field import FieldInfo, colour_hist, is_cut
        from .lines import white_map
        from .pipeline import _keep_extras, _new_tracker
        from .teams import pitch_ref, shirt_feature
        from . import ball as ballmod
        det = make_detector(cfg)
        if dev:
            det.predict_kw = dict(device=dev, half=True)
        bf = BallFinder(opt["ball_model"], opt["tile"] or 640, opt["every"], opt["scan"], opt["window"], device=dev) if opt.get("ball_model") else None
        cap = cv2.VideoCapture(str(video))
        lead = a - bstep if k > 0 else a  # one analysed frame early: camera only
        cap.set(cv2.CAP_PROP_POS_FRAMES, lead)
        S = dict(rows=[], feats=defaultdict(list), ballframes=[], meta=[], seg=0, roles={}, camlog=[], acc=np.eye(3),
                 featn={}, featf={}, camH={}, white={}, extras=[], model_s=[0.0, 0.0], prev_hist=None, last_boxes=np.zeros((0, 4)), wide_prev=k > 0)
        cam, trk, nextid = Camera(), None, 1
        n_an, said, t0 = 0, 0, time.time()
        fi = lead
        while fi < b:
            if not cap.grab():
                break
            if fi % bstep:
                fi += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            if fi < a:
                S["prev_hist"] = colour_hist(frame)
                cam(frame, S["last_boxes"])
                fi += 1
                continue
            t = fi / fps
            is_det = fi % dstep == 0
            hist = colour_hist(frame)
            cut = is_cut(S["prev_hist"], hist, cfg)
            S["prev_hist"] = hist
            field = FieldInfo(frame, cfg)
            wide = field.field_frac >= cfg.min_field_frac if cfg.mode == "broadcast" else True
            pb = pc = yb = yc = None
            if wide and is_det:
                w0 = time.time()
                pb, pc, yb, yc = det(frame)
                S["model_s"][0] += time.time() - w0
                _keep_extras(S, det, frame, fi, t, Path(out))
                keep = []
                for i, bx in enumerate(pb):
                    bw, bh = bx[2] - bx[0], bx[3] - bx[1]
                    if field.on_field((bx[0] + bx[2]) / 2, bx[3], margin=6) and \
                            field.grass_frac(bx[0] - 0.3 * bw, bx[3] - 0.05 * bh, bx[2] + 0.3 * bw, bx[3] + 0.2 * bh) > 0.35:
                        keep.append(i)
                roles = [det.last_roles[i] for i in keep]
                pb, pc = pb[keep], pc[keep]
                if cfg.mode == "broadcast" and len(pb) >= 3 and np.median(pb[:, 3] - pb[:, 1]) / frame.shape[0] > cfg.max_player_h:
                    wide = False
            if cut or not wide or (not S["wide_prev"] and trk is None):
                S["seg"] += 1
                if trk is not None:
                    nextid = trk.next_id
                trk = None
                cam.reset()
                S["acc"] = np.eye(3)
                if bf:
                    bf.forget()
            S["wide_prev"] = wide
            S["meta"].append((fi, round(t, 3), "wide" if wide else "skip", S["seg"], int(cut)))
            if wide:
                M, H, cam_ok = cam(frame, S["last_boxes"])
                M3 = np.vstack([M, [0, 0, 1]])
                S["acc"] = M3 @ S["acc"]
                S["camH"][fi] = H
                S["camlog"].append((fi, S["seg"], int(cam_ok), *[round(float(v), 5) for v in M.flatten()]))
                if is_det:
                    if trk is None:
                        trk = _new_tracker(fps / dstep, cfg, nextid)
                    ref = pitch_ref(frame, cfg)
                    feats = [shirt_feature(frame, bx, cfg, ref) for bx in pb]
                    boxes = []
                    for tid, bx, c, j in trk.update(S["acc"][:2], pb, pc, feats):
                        S["rows"].append((fi, round(t, 3), S["seg"], tid, *[round(float(v), 1) for v in bx], round(float(c), 3), roles[j]))
                        rc = S["roles"].setdefault(tid, {})
                        rc[roles[j]] = rc.get(roles[j], 0) + 1
                        f = feats[j]
                        if f is not None:
                            if len(S["feats"][tid]) < 25:
                                S["feats"][tid].append(f)
                            S["featn"][tid] = S["featn"].get(tid, 0) + 1
                            ff = S["featf"].setdefault(tid, [])
                            if S["featn"][tid] % 3 == 1 and len(ff) < 600:
                                ff.append((fi, f))
                        boxes.append(bx)
                    S["acc"] = np.eye(3)
                    S["last_boxes"] = np.array(boxes).reshape(-1, 4) if boxes else pb
                lb = S["last_boxes"]
                hfun = ballmod.height_model(lb)
                mb, mc = np.zeros((0, 4)), []
                if bf:
                    bf.move(M)
                    if bf.due():
                        w0 = time.time()
                        mb, mc = bf(frame, field)
                        S["model_s"][1] += time.time() - w0
                cands = blobs(frame, field, cfg, lb)
                for bs, cs, lo, hi, mg in ((yb, yc, 0.55, 0.45, 8), (mb, mc, 0.85, 0.5, 12)):
                    for bx, c in zip(bs if bs is not None else [], cs if cs is not None else []):
                        cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                        if field.on_field(cx, cy, margin=mg):
                            cands.append((float(cx), float(cy), float(lo + hi * c), hfun(cy)))
                cands.sort(key=lambda v: -v[2])
                S["ballframes"].append(dict(f=fi, t=t, seg=S["seg"], cands=cands[:10], M=M3))
                if fi in opt["line_frames"]:
                    S["white"][fi] = cv2.imencode(".png", white_map(frame, lb).astype(np.uint8) * 255, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
            n_an += 1
            fi += 1
            if time.time() - said > 30:
                said = time.time()
                q.put(("at", k, (fi - a) / max(1, b - a)))
        cap.release()
        S["nextid"] = trk.next_id if trk is not None else nextid
        S["tiles"] = (bf.calls, bf.work) if bf else (0, 0)
        S["seconds"] = time.time() - t0
        S["last_frame"] = fi
        for key in ("prev_hist", "acc", "extra_last"):
            S.pop(key, None)
        p = Path(out) / f"part_{k}.pkl"
        p.with_suffix(".tmp").write_bytes(pickle.dumps(S))
        p.with_suffix(".tmp").rename(p)  # a part is either whole or not there
        q.put(("done", k, S["seconds"]))
    except Exception:
        q.put(("fail", k, traceback.format_exc()))


def video_fps(video):
    cap = cv2.VideoCapture(str(video))
    return cap.get(cv2.CAP_PROP_FPS) or 25.0


def pass1(video, out, cfg, start=0.0, end=None, workers=None, ball_model=None, tile=640, every=2, scan=3, window=384,
          line_every_s=1.0, line_seeds=(), log=print):
    from .pipeline import _steps
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    f0 = int(start * fps)
    f1 = min(n, int(end * fps)) if end else n
    bstep, dstep = _steps(fps, cfg)
    base = f0 - f0 % bstep
    ck = out / "checkpoint.pkl"
    sig = repr((f0, f1, str(ball_model), tile, every, scan, window, line_every_s, sorted(line_seeds), Path(video).stat().st_size,
                {k: v for k, v in cfg.__dict__.items() if k != "extra"}))
    if ck.exists():
        S = pickle.loads(ck.read_bytes())
        if S.get("sig") == sig:
            log("stage 1 was already done with these settings: using it")
            return S
        log("settings changed since the saved stage 1: doing it again")
        for f in ("checkpoint.pkl", "camera_h.pkl", "pitch_anchors.pkl"):
            (out / f).unlink(missing_ok=True)
    unit = np.lcm(dstep, bstep * max(1, every))
    import torch
    cpu = max(1, os.cpu_count() or 1)
    # with graphics cards a process often waits for its card, so there is room for a few more than the cores
    W = workers or (min(8, cpu + cpu // 2) if torch.cuda.is_available() else cpu)
    W = max(1, min(W, int((f1 - base) / (20 * fps)) or 1))
    cuts = [base] + [int(round((base + (f1 - base) * i / W) / unit) * unit) for i in range(1, W)] + [f1]
    step = max(1, int(round(line_every_s * fps / bstep)))
    an = range(base, f1, bstep)
    line_frames = set(an[::step]) | {an[int(np.argmin(np.abs(np.arange(base, f1, bstep) - s)))] for s in line_seeds}
    opt = dict(ball_model=str(ball_model) if ball_model else None, tile=tile, every=every, scan=scan, window=window, workers=W)
    # changing a setting must not pick up parts made with the old one
    sg = out / "parts.txt"
    psig = sig + repr(cuts)
    if not sg.exists() or sg.read_text() != psig:
        for p in out.glob("part_*.pkl"):
            p.unlink()
        sg.write_text(psig)
    log(f"fast stage 1: {W} chunks of {(f1 - base) / fps / W / 60:.1f} min at a time")
    t0 = time.time()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    P = {}
    for k in range(W):
        if (out / f"part_{k}.pkl").exists():
            continue
        o = dict(opt, line_frames={f for f in line_frames if cuts[k] <= f < cuts[k + 1]})
        P[k] = ctx.Process(target=_chunk, args=(k, str(video), str(out), cfg, cuts[k], cuts[k + 1], f1, fps, bstep, dstep, o, q))
        P[k].start()
    left, at, said = set(P), {k: 0.0 for k in P}, time.time()
    looked = time.time()
    while left:
        try:
            kind, k, v = q.get(timeout=20)
        except queue.Empty:
            kind = None
        if kind is None or time.time() - looked > 20:  # a killed process sends no message: look for it
            looked = time.time()
            gone = [j for j in left if not P[j].is_alive() and j != (k if kind else None)]
            lost = [j for j in gone if not (out / f"part_{j}.pkl").exists()]
            if lost:
                try:  # its last words may still be in the queue
                    while kind != "fail":
                        kind, k, v = q.get(timeout=2)
                except queue.Empty:
                    for p in P.values():
                        p.terminate()
                    raise RuntimeError(f"chunk {lost[0]} stopped without a message (out of memory?). Run again: finished chunks are kept")
            else:
                left -= set(gone)
            if kind is None:
                continue
        if kind == "fail":
            for p in P.values():
                p.terminate()
            raise RuntimeError(f"chunk {k} failed:\n{v}")
        if kind == "done":
            left.discard(k)
            at[k] = 1.0
        else:
            at[k] = v
        if time.time() - said > 60:
            said = time.time()
            d = (sum(at.values()) + W - len(at)) / W
            log(f"  {100 * d:5.1f}%  ({d * (f1 - base) / fps / (time.time() - t0):.1f}x real time)")
    for p in P.values():
        p.join()
    parts = [pickle.loads((out / f"part_{k}.pkl").read_bytes()) for k in range(W)]
    S = merge(parts)
    S.update(fps=fps, bstep=bstep, dstep=dstep, range=(f0, f1), next=f1, sig=sig)
    pickle_ck = pickle.dumps(S)
    ck.write_bytes(pickle_ck)
    for k in range(W):
        (out / f"part_{k}.pkl").unlink()
    sg.unlink()
    tot = sum(p["seconds"] for p in parts)
    log(f"  where the time went: player model {100 * sum(p['model_s'][0] for p in parts) / tot:.0f}%, ball model "
        f"{100 * sum(p['model_s'][1] for p in parts) / tot:.0f}%, everything else {100 - 100 * sum(sum(p['model_s']) for p in parts) / tot:.0f}%")
    c, tl = S["tiles"]
    log(f"stage 1 done in {time.time() - t0:.0f}s" + (f"; the ball model did the work of {tl / max(1, c):.1f} tiles a time" if c else ""))
    return S


def merge(parts):
    """Chunks one after another. Track numbers and segments are shifted so that they stay unique; the camera keeps
    running through a join (same segment) unless there was a cut there."""
    S = dict(rows=[], feats=defaultdict(list), ballframes=[], meta=[], roles={}, camlog=[], featn={}, featf={}, camH={},
             white={}, extras=[], tiles=[0, 0])
    tid0 = seg0 = 0
    for k, p in enumerate(parts):
        sg = lambda s: s + seg0
        S["rows"] += [(r[0], r[1], sg(r[2]), r[3] + tid0, *r[4:]) for r in p["rows"]]
        for key in ("feats", "roles", "featn", "featf"):
            for t, v in p[key].items():
                S[key][t + tid0] = v
        S["ballframes"] += [dict(b, seg=sg(b["seg"])) for b in p["ballframes"]]
        S["meta"] += [(m[0], m[1], m[2], sg(m[3]), m[4]) for m in p["meta"]]
        S["camlog"] += [(c[0], sg(c[1]), *c[2:]) for c in p["camlog"]]
        S["camH"].update(p["camH"])
        S["white"].update(p["white"])
        S["extras"] += p["extras"]
        S["tiles"] = [S["tiles"][0] + p["tiles"][0], S["tiles"][1] + p["tiles"][1]]
        tid0 += p["nextid"]
        seg0 += p["seg"]  # the next chunk's segment 0 goes on in this chunk's last segment
    S["nextid"] = tid0 + 1
    return S

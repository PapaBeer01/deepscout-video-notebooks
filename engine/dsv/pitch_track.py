"""Screen -> pitch mapping by following the camera and snapping to the white lines.

Start from one or more trusted readings ("seeds": hand-marked pitch points), carry the mapping with the
measured camera movement, and every `every_s` seconds snap it onto the painted lines (lines.refine).
A snap is only kept when the lines really match (lines.good). After a cut, or when the lines stop
matching, the view is found again by trying earlier good views of the same match ("bank").
Frames that are not close to a good snap get no mapping at all: better missing than wrong.
"""
import pickle

import cv2
import numpy as np

from . import lines, pitch


def carry(frames, segments, camera, snapped, max_gap, max_side):
    """Like pitch.carry, but frames far from any good snap get no mapping (better missing than wrong)."""
    full = pitch.carry(frames, segments, camera, snapped)
    fwd_age, bwd_age = {}, {}
    age, seg_prev = None, None
    for f in frames:
        seg = segments.get(f)
        age = None if seg != seg_prev else age
        age = 0 if f in snapped else (age + 1 if age is not None else None)
        fwd_age[f], seg_prev = age, seg
    age, seg_prev = None, None
    for f in reversed(frames):
        seg = segments.get(f)
        age = None if seg != seg_prev else age
        age = 0 if f in snapped else (age + 1 if age is not None else None)
        bwd_age[f], seg_prev = age, seg
    out = {}
    for f, v in full.items():
        a, b = fwd_age.get(f), bwd_age.get(f)
        if f in snapped or (a is not None and b is not None and a + b <= max_gap) or \
                min(x for x in (a, b, 10 ** 9) if x is not None) <= max_side:
            out[f] = v
    return out


def homographies(video, S, out, cfg, log=print):
    """Stage 2 hook (used instead of stage2.homographies when --pitch-track is given)."""
    from .stage2 import _boxes_lookup
    frames = [bf["f"] for bf in S["ballframes"]]
    segs = {bf["f"]: bf["seg"] for bf in S["ballframes"]}
    ck = out / "camera_h.pkl"
    if ck.exists():
        camH = pickle.loads(ck.read_bytes())
    else:
        camH = pitch.camera_homographies(video, frames, segs, _boxes_lookup(S), log=log)
        ck.write_bytes(pickle.dumps(camH))
    seeds = {}
    for f, pts in pitch.ManualPoints(cfg.extra["pitch_track"]).anchors(video, S["fps"]).items():
        circ = pts.pop("circle", None)
        r = pitch.fit_with_circle(pts, circ) if circ else pitch.fit(pts)
        if r:
            seeds[f] = r[0]
    log(f"pitch: {len(seeds)} seed view(s)")
    return track(video, frames, segs, camH, seeds, S["fps"], S["bstep"], _boxes_lookup(S),
                 every_s=cfg.extra.get("pitch_every_s", 1.0), log=log)


class _Bank:
    """Earlier good views; quick to score against a new frame."""

    def __init__(self, gap_frames):
        self.items, self.last, self.gap = [], -10 ** 9, gap_frames

    def add(self, f, H):
        if f - self.last >= self.gap:
            self.items.append(H)
            self.last = f

    def candidates(self, dist, region, k=3):
        if not self.items:
            return []
        sc = [(lines.score(H, dist, region)[0], i) for i, H in enumerate(self.items)]
        sc.sort()
        return [self.items[i] for _, i in sc[:k]]


def _snap(cands, dist, region):
    best = None
    for c in cands:
        if c is None or not np.all(np.isfinite(c)):
            continue
        try:
            R = lines.refine(c, dist, region, iters=3)
        except (cv2.error, np.linalg.LinAlgError, ValueError):  # a degenerate view: just skip it
            continue
        if lines.good(R[1:]) and (best is None or R[1] < best[1]):
            best = R
    return best


def _pass(video, frames, segs, camH, seeds, boxes_at, check, bank, stop_at=None, log=print):
    """One forward pass. Returns {frame: (H, mean_px)} of good snaps."""
    anchors = {}
    want = set(check) | set(seeds)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    fi, H, fails, prev_seg, k = frames[0], None, 0, None, 0
    fset = set(frames)
    last = stop_at if stop_at is not None else frames[-1]
    n_done = 0
    while fi <= last:
        if not cap.grab():
            break
        if fi not in fset:
            fi += 1
            continue
        seg = segs.get(fi)
        if seg != prev_seg:
            H, fails = None, 0
        elif H is not None:
            H = H @ np.linalg.inv(camH.get(fi, np.eye(3)))
        if fi in want:
            _, img = cap.retrieve()
            dist, region = lines.line_map(img, boxes_at(fi) if boxes_at else None)
            cands = [seeds.get(fi), H] if H is not None else [seeds.get(fi)] + bank.candidates(dist, region)
            best = _snap(cands, dist, region)
            if best is None and H is not None and fails >= 1:  # drifting: also try earlier good views
                best = _snap(bank.candidates(dist, region), dist, region)
            if best is not None:
                H, fails = best[0], 0
                anchors[fi] = (H, best[1])
                bank.add(fi, H)
            else:
                fails += 1
                if fails >= 3:
                    H = None
            n_done += 1
            if n_done % 300 == 0:
                log(f"  pitch lines: {n_done} checks, {len(anchors)} good snaps")
        prev_seg = seg
        fi += 1
    return anchors


def track(video, frames, segs, camH, seeds, fps, bstep, boxes_at=None, every_s=1.0, log=print):
    """seeds: {frame: H}. Returns {frame: (H, source, err)} like pitch.build()."""
    frames = sorted(frames)
    step = max(1, int(round(every_s * fps / bstep)))
    check = frames[::step]
    seeds = {frames[int(np.argmin(np.abs(np.array(frames) - f)))]: H for f, H in seeds.items()}
    bank = _Bank(gap_frames=int(5 * fps))
    for H in seeds.values():
        bank.items.append(H)
    anchors = _pass(video, frames, segs, camH, seeds, boxes_at, check, bank, log=log)
    if anchors:  # second pass for the stretch before the first good snap, now that the bank knows the match
        first = min(anchors)
        if first > frames[0]:
            early = _pass(video, frames, segs, camH, {}, boxes_at, [f for f in check if f < first], bank,
                          stop_at=first, log=log)
            anchors.update(early)
    snapped = {f: (H, err) for f, (H, err) in anchors.items()}
    out = carry(frames, segs, camH, snapped, max_gap=int(4 * fps / bstep), max_side=int(1.5 * fps / bstep))
    log(f"pitch lines: {len(anchors)} good snaps from {len(check)} checks; {len(out)} of {len(frames)} frames mapped")
    return out

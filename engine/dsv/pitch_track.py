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
    if S.get("camH"):  # measured in stage 1 (fast.py)
        camH = S["camH"]
    elif ck.exists():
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
                 every_s=cfg.extra.get("pitch_every_s", 1.0), log=log, white=S.get("white"), workers=cfg.extra.get("workers", 1))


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
        # quick look first (distance only, a spread of at most 60 views), then the best few in full
        pick = range(len(self.items)) if len(self.items) <= 60 else sorted(set(np.linspace(0, len(self.items) - 1, 60).astype(int)))
        sc = sorted((lines.quick(self.items[i], dist), i) for i in pick)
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
            best = lines.right_touchline(R, dist, region) or best
    return best


RETRY = 6    # a doubtful view is compared with the earlier ones when it is found, then at every 6th check: a wrong one starts there
SURE = 1.5  # half-res px: a fit this close is right; between this and lines.good()'s limit it can be a look-alike


def _better(best, cands, dist, region):
    """A fit can be "good" and still wrong (seen: the halfway line and touchlines right, the penalty box 5 m out), and
    following the camera would keep it. So a fit that is not SURE has to beat the earlier good views."""
    if best is not None and best[1] <= SURE:
        return best
    alt = _snap(cands, dist, region)
    return alt if best is None or (alt is not None and alt[1] < best[1]) else best


def _pass(video, frames, segs, camH, seeds, boxes_at, check, bank, stop_at=None, log=print, white=None):
    """One forward pass. Returns {frame: (H, mean_px)} of good snaps."""
    if white:
        return _pass_saved(frames, segs, camH, seeds, check, bank, stop_at, white, log)
    anchors = {}
    want = set(check) | set(seeds)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    fi, H, fails, prev_seg, run = frames[0], None, 0, None, 0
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
            if (best is not None and best[1] > SURE and run % RETRY == 0) or (best is None and fails >= 1):
                best = _better(best, bank.candidates(dist, region), dist, region)  # doubtful, or drifting: try earlier good views
            run = run + 1 if best is not None else 0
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


def _pass_saved(frames, segs, camH, seeds, check, bank, stop_at, white, log):
    """_pass without the video: the white lines were saved in stage 1."""
    anchors, H, fails, prev_seg, run = {}, None, 0, None, 0
    want = set(check) | set(seeds)
    for f in frames:
        if stop_at is not None and f > stop_at:
            break
        seg = segs.get(f)
        if seg != prev_seg:
            H, fails = None, 0
        elif H is not None:
            H = H @ np.linalg.inv(camH.get(f, np.eye(3)))
        prev_seg = seg
        if f not in want or f not in white:
            continue
        dist, region = lines.line_dist(cv2.imdecode(white[f], cv2.IMREAD_GRAYSCALE) > 0)
        cands = [seeds.get(f), H] if H is not None else [seeds.get(f)] + bank.candidates(dist, region)
        best = _snap(cands, dist, region)
        if (best is not None and best[1] > SURE and run % RETRY == 0) or (best is None and fails >= 1):
            best = _better(best, bank.candidates(dist, region), dist, region)
        run = run + 1 if best is not None else 0
        if best is not None:
            H, fails = best[0], 0
            anchors[f] = (H, best[1])
            bank.add(f, H)
        else:
            fails += 1
            if fails >= 3:
                H = None
    return anchors


def _fill_back(frames, segs, camH, anchors, check, bank, white, log):
    """Checks that failed (or came before the first view) are done again backwards from the next good view."""
    todo, runs = [f for f in check if f not in anchors and f in white], []
    order = sorted(anchors)
    at = {f: i for i, f in enumerate(frames)}
    import bisect
    for f in todo:
        i = bisect.bisect_right(order, f)
        if i < len(order) and segs.get(order[i]) == segs.get(f):
            if not runs or runs[-1][0] != order[i]:
                runs.append((order[i], f))
    n = 0
    for start, first in runs:
        fr = frames[at[first]:at[start] + 1]
        back = {a: np.linalg.inv(camH.get(b, np.eye(3))) for a, b in zip(fr, fr[1:])}
        lo, hi = fr[0], fr[-1]
        got = _pass_saved(fr[::-1], segs, back, {start: anchors[start][0]}, [f for f in check if lo <= f < hi and f not in anchors], bank, None, white, log)
        got.pop(start, None)
        n += len(got)
        anchors.update(got)
    if n:
        log(f"pitch lines: {n} more views found going backwards")
    return anchors


def _part(a):
    frames, segs, camH, seeds, check, bank, white = a
    cv2.setNumThreads(1)
    return _pass_saved(frames, segs, camH, seeds, check, bank, None, white, print), bank.items


def _pass_parallel(frames, segs, camH, seeds, check, bank, white, workers, log):
    """The match in `workers` stretches at once. Each stretch finds its own first view from the seeds; the bit before
    that is then done again starting from the last good view of the stretch before it, as one long pass would."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    n = len(frames)
    cut = [n * i // workers for i in range(workers + 1)]
    jobs = []
    for a, b in zip(cut, cut[1:]):
        fr = frames[a:b]
        lo, hi = fr[0], fr[-1]
        inside = lambda d: {f: v for f, v in d.items() if lo <= f <= hi}
        jobs.append((fr, inside(segs), inside(camH), inside(seeds), [f for f in check if lo <= f <= hi], bank, inside(white)))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(_part, jobs))
    n0 = len(bank.items)
    for _, items in res:
        bank.items += items[n0:]
    anchors = {}
    for k, (an, _) in enumerate(res):
        first = min(an) if an else jobs[k][0][-1]
        if anchors and first > jobs[k][0][0]:
            last = max(anchors)
            fr = [f for f in frames if last <= f <= first]
            anchors.update(_pass_saved(fr, segs, camH, {last: anchors[last][0]}, [f for f in check if last < f < first], bank, None, white, log))
        anchors.update(an)
    return anchors


def track(video, frames, segs, camH, seeds, fps, bstep, boxes_at=None, every_s=1.0, log=print, white=None, workers=1):
    """seeds: {frame: H}. Returns {frame: (H, source, err)} like pitch.build()."""
    frames = sorted(frames)
    step = max(1, int(round(every_s * fps / bstep)))
    check = frames[::step]
    seeds = {frames[int(np.argmin(np.abs(np.array(frames) - f)))]: H for f, H in seeds.items()}
    bank = _Bank(gap_frames=int(5 * fps))
    for H in seeds.values():
        bank.items.append(H)
    if white and workers > 1 and len(check) > 60 * workers:
        anchors = _pass_parallel(frames, segs, camH, seeds, check, bank, white, workers, log)
    else:
        anchors = _pass(video, frames, segs, camH, seeds, boxes_at, check, bank, log=log, white=white)
    if anchors and white:
        anchors = _fill_back(frames, segs, camH, anchors, check, bank, white, log)
    if anchors:  # second pass for the stretch before the first good snap, now that the bank knows the match
        first = min(anchors)
        if first > frames[0]:
            early = _pass(video, frames, segs, camH, {}, boxes_at, [f for f in check if f < first], bank,
                          stop_at=first, log=log, white=white)
            anchors.update(early)
    snapped = {f: (H, err) for f, (H, err) in anchors.items()}
    out = carry(frames, segs, camH, snapped, max_gap=int(4 * fps / bstep), max_side=int(1.5 * fps / bstep))
    log(f"pitch lines: {len(anchors)} good snaps from {len(check)} checks; {len(out)} of {len(frames)} frames mapped")
    return out

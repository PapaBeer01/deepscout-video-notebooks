"""Player snapshots for tagging: the clearest pictures of each long track, shirt numbers read where
legible, and contact sheets to tag by hand.

    python -m dsv.snapshots VIDEO RESULTS_FOLDER [--max-tracks 160]

Writes RESULTS/players/: sheet_01.jpg ... (numbered tiles), crops/<track>.jpg, tags.csv
(track_id, team, role, detections, minutes, number_guess, number_conf, name). Fill in `name` (or the
number) for the tracks you know; Stage 3 spreads the tags to the rest.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TILE_W, TILE_H = 150, 230


def _isolated(rows):
    """Per frame: how far each box is from its nearest neighbour (in box widths); 9 if alone."""
    out = np.full(len(rows), 9.0)
    for _, g in rows.groupby("frame"):
        if len(g) < 2:
            continue
        cx = ((g.x1 + g.x2) / 2).values
        cy = g.y2.values
        w = (g.x2 - g.x1).values
        d = np.hypot(cx[:, None] - cx[None], cy[:, None] - cy[None])
        np.fill_diagonal(d, 1e9)
        out[rows.index.get_indexer(g.index)] = d.min(1) / np.maximum(w, 1)
    return out


def pick_frames(tracks, tracklets, max_tracks=120, per_track=4):
    """Choose the longest player tracks and, for each, frames where the player is big and alone."""
    tl = tracklets[tracklets.team.isin(["A", "B"]) | tracklets.role.isin(["goalkeeper", "referee"])]
    tl = tl[~tl.role.isin(["off_pitch"])].sort_values("detections", ascending=False).head(max_tracks)
    t = tracks[tracks.track_id.isin(tl.track_id)].copy().reset_index(drop=True)
    t["h"] = t.y2 - t.y1
    t["iso"] = _isolated(t)
    t["score"] = t.h * np.clip(t.iso, 0, 3) * t.conf
    picks = {}
    for tid, g in t.groupby("track_id"):
        g = g.sort_values("score", ascending=False)
        chosen = []
        for r in g.itertuples():  # spread the picks out in time
            if all(abs(r.frame - c.frame) > 50 for c in chosen):
                chosen.append(r)
            if len(chosen) == per_track:
                break
        picks[tid] = chosen
    return tl, picks


def read_crops(video, picks, pad=0.12):
    want = defaultdict(list)
    for tid, rs in picks.items():
        for r in rs:
            want[r.frame].append((tid, r))
    cap = cv2.VideoCapture(str(video))
    crops = defaultdict(list)
    for f in sorted(want):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        H, W = img.shape[:2]
        for tid, r in want[f]:
            w, h = r.x2 - r.x1, r.y2 - r.y1
            x1, y1 = int(max(0, r.x1 - pad * w)), int(max(0, r.y1 - pad * h))
            x2, y2 = int(min(W, r.x2 + pad * w)), int(min(H, r.y2 + pad * h))
            if x2 - x1 > 4 and y2 - y1 > 8:
                crops[tid].append(img[y1:y2, x1:x2].copy())
    return crops


class NumberReader:
    """Reads shirt numbers (1-99) on the torso with EasyOCR; None when it isn't installed."""

    def __init__(self, gpu=None):
        try:
            import easyocr
            import torch
            self.r = easyocr.Reader(["en"], gpu=torch.cuda.is_available() if gpu is None else gpu, verbose=False)
        except Exception:
            self.r = None

    def __call__(self, crop):
        if self.r is None:
            return None, 0.0
        h, w = crop.shape[:2]
        torso = crop[int(0.15 * h):int(0.6 * h), int(0.1 * w):int(0.9 * w)]
        if torso.shape[0] < 12:
            return None, 0.0
        big = cv2.resize(torso, None, fx=max(1, 96 / torso.shape[0]), fy=max(1, 96 / torso.shape[0]),
                         interpolation=cv2.INTER_CUBIC)
        best = (None, 0.0)
        for img in (big, 255 - big):  # dark numbers on light shirts and the other way round
            for _, txt, c in self.r.readtext(img, allowlist="0123456789", detail=1):
                if txt.isdigit() and 1 <= int(txt) <= 99 and len(txt) <= 2 and c > best[1]:
                    best = (int(txt), float(c))
        return best


def make_sheets(out, tl, crops, numbers, colours, per_sheet=40, cols=8):
    ids = [t for t in tl.track_id if crops.get(t)]
    sheets = []
    for s in range(0, len(ids), per_sheet):
        chunk = ids[s:s + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = np.full((rows * TILE_H, cols * TILE_W, 3), 255, np.uint8)
        for i, tid in enumerate(chunk):
            r, c = divmod(i, cols)
            tile = np.full((TILE_H, TILE_W, 3), 255, np.uint8)
            cr = max(crops[tid], key=lambda im: im.shape[0])
            sc = min((TILE_W - 10) / cr.shape[1], (TILE_H - 50) / cr.shape[0])
            im = cv2.resize(cr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            y0, x0 = 30, (TILE_W - im.shape[1]) // 2
            tile[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
            info = tl.set_index("track_id").loc[tid]
            col = colours.get(info.team if info.role != "referee" else "other", (150, 150, 150))
            cv2.rectangle(tile, (0, 0), (TILE_W - 1, 24), col, -1)
            txt = (0, 0, 0) if sum(col) > 380 else (255, 255, 255)
            cv2.putText(tile, f"#{tid}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, txt, 2, cv2.LINE_AA)
            n, conf = numbers.get(tid, (None, 0))
            lab = f"no. {n}?" if n is not None else ""
            mins = info.detections / 300  # ~5 detections per second
            cv2.putText(tile, f"{mins:.0f} min {lab}", (5, TILE_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1,
                        cv2.LINE_AA)
            cv2.rectangle(tile, (0, 0), (TILE_W - 1, TILE_H - 1), (210, 210, 210), 1)
            sheet[r * TILE_H:(r + 1) * TILE_H, c * TILE_W:(c + 1) * TILE_W] = tile
        p = out / f"sheet_{s // per_sheet + 1:02d}.jpg"
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        sheets.append(p)
    return sheets


def run(video, res, max_tracks=160, log=print, colours=None):
    res = Path(res)
    out = res / "players"
    (out / "crops").mkdir(parents=True, exist_ok=True)
    tracks = pd.read_csv(res / "tracks.csv")
    tracklets = pd.read_csv(res / "tracklets.csv")
    tl, picks = pick_frames(tracks, tracklets, max_tracks)
    crops = read_crops(video, picks)
    reader = NumberReader()
    numbers = {}
    for tid, cs in crops.items():
        votes = Counter()
        for cr in cs:
            n, c = reader(cr)
            if n is not None and c > 0.6:  # small, blurry numbers give confident nonsense below this
                votes[n] += c
        if votes:
            n, v = votes.most_common(1)[0]
            numbers[tid] = (n, round(v / len(cs), 2))
        best = max(cs, key=lambda im: im.shape[0])
        cv2.imwrite(str(out / "crops" / f"{tid}.jpg"), best, [cv2.IMWRITE_JPEG_QUALITY, 90])
    colours = colours or {"A": (223, 111, 47), "B": (47, 96, 224), "other": (150, 150, 150)}
    sheets = make_sheets(out, tl, crops, numbers, colours)
    tags = tl[["track_id", "team", "role", "detections"]].copy()
    tags["minutes"] = (tags.detections / 300).round(1)
    tags["number_guess"] = [numbers.get(t, (None, 0))[0] for t in tags.track_id]
    tags["number_conf"] = [numbers.get(t, (None, 0))[1] for t in tags.track_id]
    tags["name"] = ""
    tags.to_csv(out / "tags.csv", index=False)
    log(f"snapshots: {len(crops)} tracks, {len(numbers)} with a number read"
        f"{'' if reader.r else ' (OCR not installed: pip install easyocr)'}, {len(sheets)} sheet(s) in {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("results")
    ap.add_argument("--max-tracks", type=int, default=160)
    a = ap.parse_args()
    run(a.video, a.results, a.max_tracks)

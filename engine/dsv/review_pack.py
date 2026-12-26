"""Review pack for the offline Deep Scout Tagger.

    python -m dsv.review_pack RESULTS_FOLDER VIDEO [--max-clips 150]

Makes RESULTS_FOLDER/review_pack/ (zip it, or copy the folder):
    manifest.json   players-to-be (stitched tracks), events, per-track stats, team names
    crops/          a few photos of each player-to-be
    clips/          3.5 s clips of shots, goals and doubtful events. A pass or shot is tagged when the ball leaves
                    the foot: its clip runs 1.5 s before to 2 s after. A tackle, duel, interception, recovery or save
                    is tagged when the winner has the ball, just after the contest: its clip runs 2.5 s before to 1 s
                    after, so the contest itself is in the middle. Each event says its window (clip_from, clip_to).
Open results.zip in the Deep Scout Tagger app: it reads this folder straight from the zip.

Stitching: when the tracker loses a player and starts a new track, the two pieces are joined if the new
track starts within 2 s, close enough to be reached at 9 m/s, on the same team, and it is the only
such candidate. One tag in the tagger then covers the whole chain.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

GAP_S, RUN_MS = 2.0, 9.0


def stitch(tl, pos):
    """Chains of tracks that are very likely the same player. Returns {track_id: chain_id}."""
    first = pos.sort_values("time_s").groupby("track_id").first()
    last = pos.sort_values("time_s").groupby("track_id").last()
    tl = tl[tl.track_id.isin(first.index)].copy()
    tl["fx"], tl["fy"] = first.x_m.reindex(tl.track_id).values, first.y_m.reindex(tl.track_id).values
    tl["lx"], tl["ly"] = last.x_m.reindex(tl.track_id).values, last.y_m.reindex(tl.track_id).values
    tl = tl.sort_values("first_s")
    nxt, prv = {}, {}
    starts = tl[["track_id", "team", "first_s", "fx", "fy"]].values
    for r in tl.itertuples():
        if r.team not in ("A", "B"):
            continue
        dt = starts[:, 2] - r.last_s
        ok = (starts[:, 1] == r.team) & (dt > -0.3) & (dt < GAP_S)
        if not ok.any():
            continue
        d = np.hypot(starts[ok, 3].astype(float) - r.lx, starts[ok, 4].astype(float) - r.ly)
        reach = d <= RUN_MS * np.maximum(dt[ok], 0.2) + 2.0
        cand = starts[ok][reach]
        if len(cand) == 1 and int(cand[0][0]) not in prv:
            nxt[r.track_id] = int(cand[0][0])
            prv[int(cand[0][0])] = r.track_id
    chain = {}
    cid = 0
    for t in tl.track_id:
        if t in prv:
            continue
        cid += 1
        k = t
        while k is not None and k not in chain:
            chain[k] = cid
            k = nxt.get(k)
    return chain


WON_BALL = ("tackle/duel won", "interception", "recovery", "save/block")


def clip_window(etype):
    """Seconds before and after the event's moment that its clip covers."""
    return (2.5, 1.0) if etype in WON_BALL else (1.5, 2.0)


def _clip(video, tr, sc, full, win, t, track, etype, path):
    """Cut one clip centred on the player. Returns its window (from, to) around the event, or None."""
    (VW, VH), (cw, ch) = full, win
    pre, post = clip_window(etype)
    b = tr[(tr.track_id == track) & tr.time_s.between(t - pre, t + post)] if pd.notna(track) else tr.iloc[:0]
    if len(b) and (cw, ch) != (VW, VH):
        cx, cy = float(((b.x1 + b.x2) / 2).median() * sc), float(((b.y1 + b.y2) / 2).median() * sc)
        x0, y0 = int(min(max(0, cx - cw / 2), VW - cw)) // 2 * 2, int(min(max(0, cy - ch / 2), VH - ch)) // 2 * 2
        vf = f"crop={cw}:{ch}:{x0}:{y0}"
    else:
        vf = "scale='min(1280,iw)':-2"
    t0 = max(0.0, t - pre)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t0:.2f}", "-i", str(video), "-t", f"{t + post - t0:.2f}",
           "-vf", vf, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(path)]
    return (round(t0 - t, 2), post) if subprocess.run(cmd).returncode == 0 else None


def _photos(video, want, folder):
    """One reader's share of the photos. Returns [(chain, k, file name)]."""
    cap, done = cv2.VideoCapture(str(video)), []
    at, img = None, None
    for f, c, k, x1, y1, x2, y2 in want:
        if f != at:  # the same frame often holds several players: read it once
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            at = f if ok else None
        if at is None:
            continue
        h, w = img.shape[:2]
        bw, bh = x2 - x1, y2 - y1
        a, b_ = int(max(0, y1 - 0.15 * bh)), int(min(h, y2 + 0.1 * bh))
        l, r_ = int(max(0, x1 - 0.35 * bw)), int(min(w, x2 + 0.35 * bw))
        im = img[a:b_, l:r_]
        if im.size == 0:
            continue
        # bigger photos (240 px tall), Lanczos + light sharpening: tactical-camera players are only ~40-60 px tall
        th = 240
        im = cv2.resize(im, (max(1, int(th * im.shape[1] / max(1, im.shape[0]))), th), interpolation=cv2.INTER_LANCZOS4)
        im = cv2.addWeighted(im, 1.5, cv2.GaussianBlur(im, (0, 0), 2.0), -0.5, 0)
        name = f"c{c}_{k}.jpg"
        cv2.imwrite(str(folder / name), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        done.append((c, k, name))
    return done


def build(res, video, max_clips=150, max_missed=30, log=print, lineup=None, video_start=None, max_people=300, workers=4):
    res, video = Path(res), Path(video)
    out = res / "review_pack"
    (out / "crops").mkdir(parents=True, exist_ok=True)
    (out / "clips").mkdir(exist_ok=True)
    tl = pd.read_csv(res / "tracklets.csv")
    pos = pd.read_csv(res / "positions.csv")
    tr = pd.read_csv(res / "tracks.csv")
    ev = pd.read_csv(res / "events.csv") if (res / "events.csv").exists() else pd.DataFrame()
    st = pd.read_csv(res / "player_stats_tracks.csv") if (res / "player_stats_tracks.csv").exists() else pd.DataFrame()
    ph = pd.read_csv(res / "physical_tracks.csv") if (res / "physical_tracks.csv").exists() else pd.DataFrame()
    teams = json.loads((res / "teams.json").read_text()) if (res / "teams.json").exists() else {}

    if (res / "identity.csv").exists():  # dsv/identity.py: sure chains, and which chains are probably one player
        idt = pd.read_csv(res / "identity.csv")
        chain, who = dict(zip(idt.track_id, idt.chain)), dict(zip(idt.chain, idt.player))
        for t in tl.track_id[~tl.track_id.isin(idt.track_id)]:  # referees, staff and others: one piece each
            chain[int(t)] = who[int(t)] = int(t)
    else:
        chain, who = stitch(tl, pos), {}
    seen_s = pos.groupby("track_id").time_s.agg(lambda s: s.max() - s.min())
    log(f"review pack: {len(chain)} tracks stitched into {len(set(chain.values()))} players-to-be")

    cap = cv2.VideoCapture(str(video))
    VW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    sc = VW / 1280.0 if tr.x2.max() <= 1281 and VW > 1300 else 1.0  # boxes saved at the processing size
    # photos: per chain, up to 4 of the biggest boxes, spread over different member tracks / times
    chains = {}
    for t, c in chain.items():
        chains.setdefault(c, []).append(t)
    tr["h"] = tr.y2 - tr.y1
    want = []
    keep_chains = []
    for c, ts in chains.items():
        secs = float(sum(seen_s.get(t, 0) for t in ts))
        if secs < 5 and not (len(ev) and ev.track.isin(ts).any()):
            continue  # very short fragments with no on-ball action: not worth a tag
        keep_chains.append(c)
        b = tr[tr.track_id.isin(ts)]
        if not len(b):
            continue
        b = b.sort_values("h", ascending=False)
        picks, used_t = [], []
        for r in b.itertuples():
            if all(abs(r.time_s - u) > 3 for u in used_t):
                picks.append(r)
                used_t.append(r.time_s)
            if len(picks) == 4:
                break
        for k, r in enumerate(picks):
            want.append((int(r.frame), c, k, r.x1 * sc, r.y1 * sc, r.x2 * sc, r.y2 * sc))
    # photos only for the people followed longest: the tagger shows 240 cards at a time, biggest first
    top = set(sorted({v[1] for v in want}, key=lambda c: -sum(float(seen_s.get(t, 0)) for t in chains[c]))[:max_people])
    want = sorted(v for v in want if v[1] in top)
    from concurrent.futures import ThreadPoolExecutor
    n = max(1, len(want) // max(1, workers) + 1)
    crops = {}
    with ThreadPoolExecutor(max(1, workers)) as ex:
        got = [r for part in ex.map(lambda w: _photos(video, w, out / "crops"), [want[i:i + n] for i in range(0, len(want), n)]) for r in part]
    for c, k, name in sorted(got):
        crops.setdefault(c, []).append(name)

    # clips: goals and shots first, then key actions, then the least certain events
    clips, wins = {}, {}
    if len(ev):
        ev = ev.reset_index().rename(columns={"index": "eid"})
        pri = np.where(ev.type.eq("shot"), 0, np.where(ev.get("key_pass", False) | ev.type.isin(["tackle/duel won", "corner", "offside"]), 1, 2))
        order = ev.assign(p=pri).sort_values(["p", "conf"])
        if "status" in ev:  # the verifier decides who needs a look: shots, then what it could not confirm, by what it is worth
            order = order[(order.p < 1) | (order.status == "check") | (order.type == "offside")]
            worth = order.get("progressive", False).fillna(False).astype(bool) | order.get("into_box", False).fillna(False).astype(bool)
            order = order.assign(w=np.where(order.p < 1, 0, np.where(worth | (order.p < 2), 1, 2)), u=(order.conf - 0.5).abs()).sort_values(["w", "u"])
            pick = order.head(max_clips)
        else:
            pick = order[(order.p < 2) | (order.conf < 0.6)].head(max_clips)
        VH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cw, ch = (min(VW, 1280), min(VH, 720)) if VW >= 1600 else (VW, VH)  # 1080p: a 1280x720 window = 1.5x zoom
        rows = list(pick.itertuples())
        with ThreadPoolExecutor(max(1, workers)) as ex:
            cut = list(ex.map(lambda r: _clip(video, tr, sc, (VW, VH), (cw, ch), r.t, r.track, r.type, out / "clips" / f"e{r.eid}.mp4"), rows))
        for r, got in zip(rows, cut):
            if got:
                clips[int(r.eid)], wins[int(r.eid)] = f"e{r.eid}.mp4", got
    # likely events the rules threw away: "did we miss a pass here?" Your answers teach the judge to add them
    missed = []
    if len(ev) and (res / "missed.csv").exists():
        ms = pd.read_csv(res / "missed.csv").head(max_missed)
        rows = list(ms.itertuples())
        with ThreadPoolExecutor(max(1, workers)) as ex:
            cut = list(ex.map(lambda r: _clip(video, tr, sc, (VW, VH), (cw, ch), r.t, r.track, "pass", out / "clips" / f"m{r.cid}.mp4"), rows))
        for r, got in zip(rows, cut):
            name = f"m{r.cid}.mp4"
            if got:
                missed.append(dict(cid=int(r.cid), t=float(r.t), team=r.team, track=int(r.track), to_track=int(r.to_track), to_team=r.to_team,
                                   guess="pass", complete=bool(r.same), p=float(r.p_real), clip=name, clip_from=got[0], clip_to=got[1]))

    # each team's kit as the footage shows it: sample photos of its most-seen players and the shirt colour
    team_photos, kit = {}, {}
    chain_team = {c: tl[tl.track_id == ts[0]].team.iloc[0] for c, ts in chains.items() if c in keep_chains}
    chain_seen = {c: sum(seen_s.get(t, 0) for t in chains[c]) for c in chain_team}
    for tm in ("A", "B", "other"):
        cs = sorted([c for c, x in chain_team.items() if x == tm and crops.get(c)], key=lambda c: -chain_seen[c])[:6]
        team_photos[tm] = [crops[c][0] for c in cs]
        px = []
        for c in cs:
            im = cv2.imread(str(out / "crops" / crops[c][0]))
            if im is None:
                continue
            h, w = im.shape[:2]
            torso = im[int(0.25 * h):int(0.5 * h), int(0.3 * w):int(0.7 * w)].reshape(-1, 3)
            hsv = cv2.cvtColor(torso[None], cv2.COLOR_BGR2HSV)[0]
            grass = (hsv[:, 0] > 30) & (hsv[:, 0] < 90) & (hsv[:, 1] > 60)
            px.append(torso[~grass])
        if px:
            allp = np.concatenate(px).astype(np.float32)
            # the shirt is the biggest colour group on the torso (skin, shadow and numbers are smaller ones)
            _, lab, cen = cv2.kmeans(allp, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3, cv2.KMEANS_PP_CENTERS)
            b_, g_, r_ = cen[np.bincount(lab.ravel(), minlength=3).argmax()].astype(int)
            kit[tm] = f"#{r_:02x}{g_:02x}{b_:02x}"

    tracks = []
    for t, c in chain.items():
        if c not in keep_chains:
            continue
        row = tl[tl.track_id == t].iloc[0]
        tracks.append(dict(id=int(t), chain=int(c), team=row.team, role=row.role, first=round(float(row.first_s), 1),
                           last=round(float(row.last_s), 1), seen=round(float(seen_s.get(t, 0)), 1)))

    def recs(df):
        return json.loads(df.to_json(orient="records")) if len(df) else []

    evr = recs(ev)
    for e in evr:
        e["clip"] = clips.get(int(e["eid"]))
        if int(e["eid"]) in wins:
            e["clip_from"], e["clip_to"] = wins[int(e["eid"])]
    man = dict(version=2, id=f"{video.stem}:{len(tracks)}:{len(evr)}", names=teams.get("names") or {"A": "Team A", "B": "Team B"},
               colours=teams.get("colours") or {"A": kit.get("A", "#2f6fdf"), "B": kit.get("B", "#e0602f")},
               kit=kit, team_photos=team_photos,
               chains=[dict(id=int(c), player=int(who.get(c, c)), crops=crops.get(c, [])) for c in keep_chains],
               missed=missed,
               tracks=tracks, events=evr, track_stats=recs(st), physical=recs(ph))
    if (res / "status.json").exists():
        man["health"] = json.loads((res / "status.json").read_text())
    if video_start:  # the check video starts here (a run with a start time): the Tagger plays events at t - video_start
        man["video_start"] = round(float(video_start), 2)
    from dsv import lineup as _lineup
    lu = _lineup.load(lineup or (res / "lineup.json"), log)
    if lu:  # the lineup the Tagger saved (formation, starting eleven, bench, shirt numbers): the Tagger fills it in
        man["lineup"] = lu
        for t in ("A", "B"):
            if lu[t].get("name"):
                man["names"][t] = lu[t]["name"]
    (out / "manifest.json").write_text(json.dumps(man))
    log(f"review pack: {len(keep_chains)} players-to-be, {sum(len(v) for v in crops.values())} photos, "
        f"{len(clips)} clips -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("video")
    ap.add_argument("--max-clips", type=int, default=150)
    ap.add_argument("--lineup", default=None, help="lineup.json saved from the Tagger's Lineups tab")
    a = ap.parse_args()
    build(a.results, a.video, a.max_clips, lineup=a.lineup)

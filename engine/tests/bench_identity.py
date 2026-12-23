"""Identity test: break Metrica tracks into pieces with gaps, then see how well they are put back together."""
from bench import *
from dsv import identity, review_pack

def broken(T, seed, mean=20, sd=.5):
    rng = np.random.default_rng(seed); n = len(T["t"]); fr = np.arange(0, n, 5); t = T["t"][fr]; rows = []; tl = []; truth = {}; tid = 0; m = len(fr)
    cam = np.c_[ar_noise(m, sd * .7, 25, rng), ar_noise(m, sd * .7, 25, rng)]
    for (tm, no), xy in ((k, v) for k, v in T.items() if isinstance(k, tuple)):
        p = xy[fr] + cam + np.c_[ar_noise(m, sd * .7, 6, rng), ar_noise(m, sd * .7, 6, rng)]; a = 0
        while a < m:
            b = min(m, a + max(5, int(rng.exponential(mean) * 5))); ix = np.arange(a, b); ix = ix[np.isfinite(p[ix, 0])]
            if len(ix) >= 5:
                tid += 1; truth[tid] = (tm, no); role = "goalkeeper" if no in (11, 25) else "player"
                rows.append(pd.DataFrame(dict(frame=fr[ix], time_s=t[ix], track_id=tid, team=tm, role=role, x_m=p[ix, 0], y_m=p[ix, 1])))
                tl.append(dict(track_id=tid, team=tm, role=role, first_s=t[ix[0]], last_s=t[ix[-1]]))
            a = b + int((rng.uniform(.4, 2) if rng.random() < .7 else rng.uniform(2, 12)) * 5)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(tl), truth

def rate(chain, truth, tl):
    d = tl.assign(c=tl.track_id.map(chain), p=tl.track_id.map(truth), s=tl.last_s - tl.first_s).dropna(subset=["c"])
    cp = d.groupby(["c", "p"]).s.sum().reset_index(); top = cp.sort_values("s").groupby("c").last(); tot = d.s.sum()
    size = d.groupby("c").s.sum().sort_values(ascending=False)
    return f"{len(size):4d} chains, {top.s.sum()/tot:.1%} of time under the right man, best 30 chains cover {size.head(30).sum()/tot:.0%}, best 60 {size.head(60).sum()/tot:.0%}"

if __name__ == "__main__":
    for g in (1, 2):
        T, e = load(g); H = halves_true(T, e)
        for mean in (40, 15):
            pos, tl, truth = broken(T, 5, mean); print(f"game {g}, pieces of ~{mean} s: {len(tl)} pieces")
            print("   old stitching ", rate(review_pack.stitch(tl, pos), truth, tl))
            print("   sure chains   ", rate(identity.link(pos, H, identity.PASSES[:1])[0], truth, tl))
            print("   players       ", rate(identity.link(pos, H)[0], truth, tl), flush=True)

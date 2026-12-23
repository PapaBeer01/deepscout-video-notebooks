"""Events and goals against Metrica open data: METRICA=folder python bench_events.py"""
from bench import *
R = dict(pos_sd=.5, ball_sd=.15, ball_miss=.2, team_err=.05, frag=30)
REAL = {1: [91.56, 3498.8, 3600.2, 3961.28], 2: [488.08, 2121.96, 2959.32, 4600.36, 4841.08]}
if __name__ == "__main__":
    q = lambda *a: None; ex = pd.DataFrame(columns=["t", "cls"])
    for g in (1, 2):
        T, e = load(g); H = halves_true(T, e)
        for nm, k in (("perfect", {}), ("realistic", R)):
            r = make(T, seed=11, **k)
            for mode in ("nearest", "touch"):
                ev, c = run_events(*r[:4], H, mode)
                print(g, nm, mode, " | ".join(f"{a}: rec {v[2]/max(1,v[0]):.0%} prec {v[2]/max(1,v[1]):.0%} ({v[1]} of {v[0]})" for a, v in full(ev, e).items()), flush=True)
        for te in (0, .05, .1):
            old = new = fo = fn = n = 0
            for s in range(1 if not te else 3):
                r = make(T, seed=20 + s, **(dict(team_err=te, frag=30, pos_sd=.5, ball_sd=.15, ball_miss=.2) if te else {}))
                h = stage3.find_halves(r[0], ex, q); hits = lambda rs: sum(any(0 < x - a < 150 for x in rs) for a in REAL[g]); bad = lambda rs: sum(not any(0 < x - a < 150 for a in REAL[g]) for x in rs)
                old += hits(h["restarts"]); fo += bad(h["restarts"]); stage3.soft_restarts(r[0], r[1], h, q); new += hits(h["restarts"]); fn += bad(h["restarts"]); n += len(REAL[g])
            print(f"   goals, {te:.0%} of tracks in the wrong team: before {old}/{n} ({fo} false), now {new}/{n} ({fn} false)", flush=True)
        one = stage3.find_halves(make(T)[0], pd.DataFrame(dict(t=[600.], cls=["gametime"])), q)
        print(f"   one false clock box at 10:00 -> match ends at {one['end']/60:.1f} min")

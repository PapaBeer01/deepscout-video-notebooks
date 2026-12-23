"""Train models/verifier.json on Metrica game 1 (our error types added), report on game 2.  METRICA=folder python train_verifier.py"""
from bench import *
from dsv import verify as V
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.optimize import linear_sum_assignment

CASES = [dict(), dict(pos_sd=.5, ball_sd=.15, ball_miss=.2, team_err=.05, frag=30), dict(pos_sd=.7, ball_sd=.2, ball_miss=.35, team_err=.08, frag=15),
         dict(pos_sd=.4, ball_sd=.15, ball_miss=.15, team_err=.03, frag=60), dict(pos_sd=1., ball_sd=.25, ball_miss=.25, team_err=.1, frag=20)]


def label(c, e, truth):
    """1 = a real pass (same team) or a real loss (other team) starts here; players = both ends are the right men"""
    y, yp = np.zeros(len(c)), np.zeros(len(c))
    num = lambda s: int(str(s).replace("Player", "")) if isinstance(s, str) else -1
    for same, G in ((1, e[e.Type == "PASS"]), (0, e[(e.Type == "BALL LOST")])):
        ix = np.flatnonzero((c.same == same) & (c.same_track == 0))
        C = np.abs(np.subtract.outer(G["Start Time [s]"].values, c.t.values[ix]))
        C[np.not_equal.outer(G.team.values, c.team.values[ix])] = 1e3
        C[C > 1.2] = 1e3
        for a, b in zip(*linear_sum_assignment(C)):
            if C[a, b] < 1e3:
                j, r = ix[b], G.iloc[a]
                y[j] = 1
                okb = num(r["To"]) == truth[c.to_track.iloc[j]][1] if same else True
                yp[j] = num(r["From"]) == truth[c.track.iloc[j]][1] and okb
    return y, yp


def data(g, seeds):
    T, e = load(g); H = halves_true(T, e); out = []
    for q, k in enumerate(CASES):
        for s in seeds:
            pos, ps, ball, tl, truth = make(T, seed=100 * s + q, **k)
            ev, c = run_events(pos, ps, ball, tl, H)
            life = {int(r.track_id): (r.first_s, r.last_s) for r in tl.itertuples()}
            if not k: life = {i: (0, 60) for i in life}
            F = V.features(c, ps, pos, life); y, yp = label(c, e, truth)
            out.append((q, F, y, yp, c))
    return out


if __name__ == "__main__":
    tr, te = data(1, (1, 2, 3)), data(2, (7,))
    F, y, yp = pd.concat([d[1] for d in tr]), np.concatenate([d[2] for d in tr]), np.concatenate([d[3] for d in tr])
    Z = V.expand(F); mu, sd = Z.mean(0), np.maximum(Z.std(0), 1e-3); Z = np.clip((Z - mu) / sd, -6, 6)
    m = dict(version=1, feats=V.FEATS, mu=mu.round(5).tolist(), sd=sd.round(5).tolist(), trained_on="Metrica open data, game 1, simulated errors")
    for q, t in (("event", y), ("players", yp)):
        lr = LogisticRegression(C=.05, max_iter=3000).fit(Z, t); m[q] = dict(w=lr.coef_[0].round(5).tolist(), b=round(float(lr.intercept_[0]), 5))
    V.MODEL.write_text(json.dumps(m))
    from sklearn.ensemble import HistGradientBoostingClassifier as HG
    hg = HG(max_iter=150, learning_rate=.06, min_samples_leaf=40).fit(F, y)
    for q, F, y, yp, c in te:
        pe, pp = V.proba(m, F); ruled = c.rule.isin(["pass"]).values
        print(f"case {q}: AUC event {roc_auc_score(y, pe):.3f} (trees {roc_auc_score(y, hg.predict_proba(F)[:,1]):.3f}) players {roc_auc_score(yp, pp):.3f} | rule events: real {y[ruled].mean():.0%}, players right {yp[ruled].mean():.0%}")
        for lo, hi in ((0, .3), (.3, .8), (.8, 1.01)):
            w = ruled & (pe >= lo) & (pe < hi); print(f"    conf {lo}-{hi}: {w.sum()} events, really real {y[w].mean() if w.any() else 0:.0%}, players right {yp[w].mean() if w.any() else 0:.0%}")
        w = ~ruled & c.rule.str.startswith("x:").values & (c.same_track == 0).values & (pe >= V.MISSED); print(f"    thrown away but p>=.6: {w.sum()}, really real {y[w].mean() if w.any() else 0:.0%}")

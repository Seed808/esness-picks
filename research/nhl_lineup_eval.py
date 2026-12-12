"""Score the lineup backtest: python nhl_lineup_eval.py BT_2025.csv BT_2026.csv MARKET.csv"""
import sys
import numpy as np, pandas as pd
from scipy.stats import poisson

ll = lambda p, y: float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
lg = lambda p: np.log(p / (1 - p))
sg = lambda z: 1 / (1 + np.exp(-z))
K = np.arange(16)


def ph(mh, ma):
    J = np.outer(poisson.pmf(K, max(mh, .2)), poisson.pmf(K, max(ma, .2)))
    return float(np.tril(J, -1).sum() + np.trace(J) * mh / (mh + ma))


def with_scale(d, s):
    return np.array([ph(r.mh - s * r.cost_h / 2 + s * r.cost_a / 2, r.ma - s * r.cost_a / 2 + s * r.cost_h / 2) for r in d.itertuples()])


mk = pd.read_csv(sys.argv[3])[["game_id", "mkt", "home_ml", "away_ml"]]
for f in sys.argv[1:3]:
    d = pd.read_csv(f)
    y = d["home_win"]
    print(f"== {f}: {len(d)} games; mean absence cost {d[['cost_h','cost_a']].stack().mean():.3f} goals;"
          f" games with a 0.15+ goal cost: {int(((d.cost_h > .15) | (d.cost_a > .15)).sum())}")
    base = None
    for s in (0, 0.5, 1.0, 1.5, 2.0):
        p = with_scale(d, s)
        e = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        if base is None:
            base = e
        diff = e - base
        print(f"  lineup scale {s}: log loss {ll(p, y):.4f}  change {diff.mean():+.5f} (se {diff.std() / np.sqrt(len(d)):.5f})")
        d[f"p{s}"] = p
    x = d.merge(mk, on="game_id")
    if len(x):
        print(f"  vs market on {len(x)} lined games: market {ll(x.mkt, x.home_win):.4f}")
        for s in (0, 1.0, 1.5):
            p = x[f"p{s}"]
            z, zm = lg(p), lg(x.mkt)
            k = zm.std() / z.std()
            ps = sg(z.mean() + k * (z - z.mean()))
            ws = [round(ll(sg(zm + w * (lg(p) - zm)), x.home_win), 4) for w in (0, .1, .2, .3)]
            u = []
            for pi, r in zip(ps, x.itertuples()):
                gap = pi - r.mkt
                if abs(gap) < .05:
                    continue
                sh = gap > 0; o = r.home_ml if sh else r.away_ml; w = (r.home_win == 1) == sh
                u.append((o / 100 if o > 0 else 100 / -o) if w else -1)
            u = np.array(u)
            print(f"   scale {s}: model {ll(p, x.home_win):.4f}, stretched {ll(ps, x.home_win):.4f} (k {k:.2f});"
                  f" blend w=0/.1/.2/.3 -> {ws}; stretched 5+ bets {len(u)}: {int((u > 0).sum())}-{int((u < 0).sum())} {u.sum():+.1f}u")

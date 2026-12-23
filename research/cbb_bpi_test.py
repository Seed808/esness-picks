"""Does ESPN BPI pick college basketball spreads better than our model? Reads saved data only."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

R = Path(__file__).resolve().parents[1]
pred = pd.read_csv(R / "theesness-data/data/espn/cbb/predictor.csv", dtype={"game_id": str})
pred = pred.sort_values("fetched_at").groupby("game_id").tail(1)
fl = pd.read_csv(R / "model/ledger/firstline_cbb.csv", dtype={"game_id": str}).dropna(subset=["away_score", "home_score"])
rows = []
for r in fl.itertuples():
    hp = R / f"model/ledger/cards/cbb/{r.game_id}.history.json"
    if not hp.exists():
        continue
    h = [x for x in json.loads(hp.read_text()) if x.get("market_line") is not None and x.get("model_line") is not None
         and x["at"] < r.kickoff_utc.replace("Z", "+00:00")]
    if not h:
        continue
    rows.append(dict(game_id=r.game_id, kick=r.kickoff_utc, mkt=float(h[-1]["market_line"]), ours=float(h[-1]["model_line"]),
                     margin=float(r.home_score) - float(r.away_score)))
d = pd.DataFrame(rows).merge(pred[["game_id", "home_pct"]], on="game_id", how="inner")
d = d[d.home_pct.between(0.5, 99.5)]
print(f"games with BPI + our line + market + final: {len(d)}  ({d.kick.min()[:10]} to {d.kick.max()[:10]})")

def grade(line, thr=0.5, mask=None):
    gap = d.mkt - line
    pick = np.where(gap > 0, 1, -1)                     # 1 = home
    cov = (d.margin + d.mkt) * pick
    m = (gap.abs() >= thr) & (cov != 0)
    if mask is not None:
        m &= mask
    w, l = int((cov[m] > 0).sum()), int((cov[m] < 0).sum())
    return f"{w}-{l} ({100 * w / max(w + l, 1):.1f}%)"

for sd in (10.0, 11.0, 12.0, 13.7):
    d[f"bpi{sd}"] = -sd * norm.ppf(d.home_pct / 100)
print("mean abs error vs final margin: market %.2f, ours %.2f, " % ((d.margin + d.mkt).abs().mean(), (d.margin + d.ours).abs().mean())
      + ", ".join(f"BPI(sd {sd}) {(d.margin + d[f'bpi{sd}']).abs().mean():.2f}" for sd in (10.0, 11.0, 12.0, 13.7)))
B = "bpi11.0"
for thr in (0.5, 2, 4):
    print(f"gap {thr}+:  ours {grade(d.ours, thr)}   BPI {grade(d[B], thr)}   50/50 {grade((d.ours + d[B]) / 2, thr)}   "
          f"market-weighted 50% {grade(0.5 * d.mkt + 0.25 * d.ours + 0.25 * d[B], thr)}")
agree = np.sign(d.mkt - d.ours) == np.sign(d.mkt - d[B])
print(f"ours and BPI agree on side: {int(agree.sum())} games -> {grade(d.ours, 0.5, agree)}; disagree -> ours {grade(d.ours, 0.5, ~agree)}, BPI {grade(d[B], 0.5, ~agree)}")
for sd in (10.0, 12.0, 13.7):
    print(f"BPI sd {sd}: gap0.5 {grade(d[f'bpi{sd}'])}, gap2 {grade(d[f'bpi{sd}'], 2)}")
# winners straight up
fav = lambda line: np.sign(-line)
for nm, line in (("market", d.mkt), ("ours", d.ours), ("BPI", d[B])):
    print(f"winner right ({nm}): {100 * (fav(line) == np.sign(d.margin)).mean():.1f}%")

"""Walk-forward test of the lineup adjustment. Usage: python nhl_lineup_bt.py DATA_DIR SEASON OUT.csv
Each game is projected from earlier games only (v2 model, actual starting goalies); lineup values are refit every
REFIT days on the previous season + this season so far. Absences = regulars (last 10 games) not dressed."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import numpy as np, pandas as pd
from scipy.stats import poisson
import edgemodels.sports.nhl_model as nm
from edgemodels.sports import nhl_lineup as L

D, season, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
REFIT = 14
load = lambda y: (pd.read_csv(f"{D}/games_{y}.csv"), pd.read_parquet(f"{D}/shots_{y}.parquet"), pd.read_csv(f"{D}/rosters_{y}.csv"))
gl, sl, rl = load(season - 1)
gc, sc, rc = load(season)
M = nm.NHLModel(sl, gl, sc, gc)
nm.N_SIMS = 200


def team_games(prep):
    ne = prep[prep["empty_net"] == 0]
    t = ne.groupby(["game_id", "team", "opp"]).agg(xg_for=("xg", "sum"), is_home=("is_home", "max")).reset_index()
    t = t.merge(t[["game_id", "team", "xg_for"]].rename(columns={"team": "opp", "xg_for": "xg_against"}), on=["game_id", "opp"])
    return t


TG = pd.concat([team_games(M.last), team_games(M.cur)])
R = pd.concat([rl, rc]).astype({"game_id": "int64"})
R["date"] = R["date"].astype(str)
gc = gc.sort_values("start_utc")
gc["d"] = pd.to_datetime(gc["date"])
played = {}
for r in gc.itertuples():
    for t in (r.home, r.away):
        played.setdefault(t, set()).add(r.d)


def p_home(mh, ma):
    k = np.arange(16)
    J = np.outer(poisson.pmf(k, mh), poisson.pmf(k, ma))
    return float(np.tril(J, -1).sum() + np.trace(J) * mh / (mh + ma))


rows, vals, repl, last_fit = [], None, 0.0, None
for d, grp in gc.groupby("d"):
    if last_fit is None or (d - last_fit).days >= REFIT:
        ids_before = set(gl["game_id"]) | set(gc[gc["d"] < d]["game_id"])
        vals, repl = L.fit_values(R[R["game_id"].isin(ids_before)], TG[TG["game_id"].isin(ids_before)])
        last_fit = d
    Rt = M.ratings(before=str(d.date()))
    for r in grp.itertuples():
        y = d - pd.Timedelta(days=1)
        g = {"game_id": r.game_id, "date": str(d.date()), "away": r.away, "home": r.home, "date_utc": r.start_utc,
             "home_b2b": y in played[r.home], "away_b2b": y in played[r.away],
             "home_goalie_id": r.home_goalie, "home_goalie_status": "Confirmed",
             "away_goalie_id": r.away_goalie, "away_goalie_status": "Confirmed"}
        c = M.project(Rt, g)
        mh, ma = c["_mh"], c["_ma"]
        cost = {}
        for side, team in (("home", r.home), ("away", r.away)):
            regs = L.regulars(R, team, r.date)
            dressed = set(R[(R["game_id"] == r.game_id) & (R["team"] == team)]["player_id"])
            absent = [p for p in regs["player_id"] if p not in dressed] if dressed else []
            cost[side] = L.absence_cost(vals, repl, absent)[0] * M.goals_per_xg
        rows.append({"game_id": r.game_id, "date": r.date, "home": r.home, "away": r.away,
                     "home_win": int(r.home_score > r.away_score), "hs": r.home_score, "as": r.away_score,
                     "mh": mh, "ma": ma, "cost_h": cost["home"], "cost_a": cost["away"], "p_base": p_home(mh, ma)})
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
print(season, len(df), "mean absence cost (goals)", round(df[["cost_h", "cost_a"]].stack().mean(), 3),
      "games with a cost > .1:", int(((df.cost_h > .1) | (df.cost_a > .1)).sum()))

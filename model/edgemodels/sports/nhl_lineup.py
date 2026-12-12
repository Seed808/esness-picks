"""
NHL lineup model: how much each skater moves his team's expected-goal margin, and what a game's absences cost.

  values      ridge regression at the game level: for every team-game, xG for minus xG against (empty nets left out)
              = sum of the dressed skaters' values - the opponent's dressed skaters' values + home ice.
              Every regular plays most games, so a value is learned mostly from the games a player missed or the
              team played without him; ridge (RIDGE_LAMBDA) keeps players with few such games near zero.
  regulars    a team's skaters who dressed in at least REGULAR_SHARE of its last 10 games
  absences    regulars not in tonight's lineup: from the dressed roster when known, otherwise ESPN's injury
              report (Out / Injured Reserve / Day-To-Day counted as out)
  cost        the absent regulars' values minus the value of the depth players who replace them (REPLACEMENT,
              the average value of skaters outside every team's regulars), converted from xG to goals
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

RIDGE_LAMBDA = 25.0
REGULAR_SHARE = 0.6
SKATERS = ("C", "L", "R", "D")


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower())


def fit_values(rosters: pd.DataFrame, team_games: pd.DataFrame, lam: float = RIDGE_LAMBDA) -> tuple[pd.Series, float]:
    """rosters: game_id, team, player_id, pos.  team_games: game_id, team, opp, xg_for, xg_against, is_home (1/0).
    Returns (value per player id in xG margin per game, replacement value)."""
    from scipy import sparse
    from scipy.sparse.linalg import lsqr
    sk = rosters[rosters["pos"].isin(SKATERS)][["game_id", "team", "player_id"]].dropna()
    sk = sk.astype({"game_id": "int64", "player_id": "int64"})
    tg = team_games.astype({"game_id": "int64"}).reset_index(drop=True)
    tg = tg.merge(sk.groupby(["game_id", "team"]).size().rename("n").reset_index(), on=["game_id", "team"])
    tg = tg[tg["n"] >= 15].reset_index(drop=True)                # need a real lineup on both sides
    tg = tg.merge(tg[["game_id", "team"]].rename(columns={"team": "opp"}), on=["game_id", "opp"]).reset_index(drop=True)
    players = np.sort(sk["player_id"].unique())
    col = {p: i for i, p in enumerate(players)}
    key = sk.groupby(["game_id", "team"])["player_id"].apply(list).to_dict()
    r, c, v = [], [], []
    for i, row in enumerate(tg.itertuples()):
        for p in key.get((row.game_id, row.team), []):
            r.append(i); c.append(col[p]); v.append(1.0)
        for p in key.get((row.game_id, row.opp), []):
            r.append(i); c.append(col[p]); v.append(-1.0)
    n, m = len(tg), len(players)
    X = sparse.csr_matrix((v, (r, c)), shape=(n, m + 1))
    X = X.tolil()
    X[:, m] = (2 * tg["is_home"].to_numpy() - 1).reshape(-1, 1)
    X = X.tocsr()
    y = (tg["xg_for"] - tg["xg_against"]).to_numpy()
    sol = lsqr(X, y, damp=np.sqrt(lam))[0]
    vals = pd.Series(sol[:m], index=players)
    games = sk.groupby("player_id").size()
    depth = games[games < games.quantile(0.35)].index           # skaters who seldom dress: replacement level
    repl = float(vals.reindex(depth).median()) if len(depth) else 0.0
    return vals, repl


def regulars(rosters: pd.DataFrame, team: str, before, n_games: int = 10) -> pd.DataFrame:
    """Skaters who dressed in REGULAR_SHARE of the team's last n games before `before` (a date string)."""
    t = rosters[(rosters["team"] == team) & (rosters["date"] < str(before)[:10]) & rosters["pos"].isin(SKATERS)]
    last = sorted(t["game_id"].unique())[-n_games:]
    if not last:
        return t.iloc[0:0]
    t = t[t["game_id"].isin(last)]
    share = t.groupby("player_id").size() / len(last)
    reg = share[share >= REGULAR_SHARE].index
    return t[t["player_id"].isin(reg)].drop_duplicates("player_id")[["player_id", "name", "pos"]]


def absence_cost(vals: pd.Series, repl: float, absent_ids) -> tuple[float, list]:
    """xG margin lost from these regulars being out (positive = the team is worse), and the players counted."""
    cost, who = 0.0, []
    for p in absent_ids:
        v = float(vals.get(p, repl))
        d = v - repl
        if d > 0:
            cost += d
            who.append((int(p), round(d, 3)))
    return cost, who


def out_from_injuries(inj_rows: list, regs: pd.DataFrame, team_name: str) -> list:
    """ESPN injury rows [team display name, espn id, name, pos, status, date] -> NHL ids of the team's regulars listed
    Out / Injured Reserve / Day-To-Day, matched by name."""
    by_name = {norm_name(n): pid for pid, n in zip(regs["player_id"], regs["name"])}
    out = []
    for row in inj_rows:
        if len(row) < 5 or norm_name(row[0]) != norm_name(team_name):
            continue
        st = str(row[4]).lower()
        if any(k in st for k in ("out", "injured", "day-to-day", "suspend")):
            pid = by_name.get(norm_name(row[2]))
            if pid is not None:
                out.append(pid)
    return out

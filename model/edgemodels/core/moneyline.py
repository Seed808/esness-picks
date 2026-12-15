"""
Moneylines and leans for every card, every sport (shown on the boards; never part of the pick record).

  book       DraftKings moneylines from the newest ESPN scoreboard snapshot that has them (no-vig chance from both sides)
  ours       spread sports: our projected margin turned into a win chance, P(margin > 0) with a normal spread of
             MARGIN_SD points (each sport's typical miss of our projected margin, from graded games Nov-Dec 2026).
             NHL / MLB: the simulated win chance the model already makes.
  value      the side whose win chance beats the book's no-vig chance (the moneyline lean)
  winner     straight-up pick from everything we have: the book's chance and ours blended on the log-odds scale with
             WINNER_MODEL_WEIGHT on ours. In every sport tested the book alone predicted winners best, so it carries most
             of the weight.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

MARGIN_SD = {"nfl": 11.8, "ncaaf": 16.0, "nba": 14.7, "cbb": 13.7}
WINNER_MODEL_WEIGHT = 0.3
NFL_ABBR = {"LAR": "LA", "WSH": "WAS"}                 # ESPN -> nflverse
ESPN_ROOT: Path | None = None                         # set by run_all: <repo>/data/espn
_index: dict = {}


def blend_winner(p_book: float, p_ours: float, w: float = None) -> float:
    """Chance the home team wins: book and our model blended on the log-odds scale (WINNER_MODEL_WEIGHT on ours)."""
    w = WINNER_MODEL_WEIGHT if w is None else w
    lg = lambda x: math.log(min(max(x, 1e-6), 1 - 1e-6) / (1 - min(max(x, 1e-6), 1 - 1e-6)))
    return 1 / (1 + math.exp(-((1 - w) * lg(p_book) + w * lg(p_ours))))


def _odds(x):
    if isinstance(x, dict):
        for k in ("close", "current", "open"):
            v = (x.get(k) or {}).get("odds")
            if v not in (None, "", "OFF", "EVEN"):
                x = v
                break
        else:
            return None
    try:
        s = str(x).replace("+", "").strip()
        return None if s.upper() in ("", "OFF") else (100 if s.upper() == "EVEN" else int(float(s)))
    except ValueError:
        return None


def _prob(ml: int) -> float:
    return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)


def fair(p: float):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def _phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _lg(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def index(sport: str) -> dict:
    """event id -> {away_ml, home_ml, away, home} from the newest snapshot of each game that carries a moneyline."""
    if sport in _index:
        return _index[sport]
    out = {}
    base = ESPN_ROOT / sport / "scoreboard" if ESPN_ROOT else None
    if base and base.exists():
        for folder in sorted(base.glob("2*")):
            for f in sorted(folder.glob("2*.json")):
                try:
                    evs = json.loads(f.read_text()).get("events", [])
                except Exception:
                    continue
                for ev in evs:
                    c = ev["competitions"][0]
                    o = (c.get("odds") or [{}])[0]
                    ml = o.get("moneyline") or {}
                    hm, am = _odds(ml.get("home")), _odds(ml.get("away"))
                    if hm is None or am is None:
                        hm, am = _odds((o.get("homeTeamOdds") or {}).get("moneyLine")), _odds((o.get("awayTeamOdds") or {}).get("moneyLine"))
                    if hm is None or am is None:
                        continue
                    t = {x["homeAway"]: x["team"].get("abbreviation") for x in c["competitors"]}
                    out[str(ev["id"])] = {"away_ml": am, "home_ml": hm, "away": t.get("away"), "home": t.get("home"),
                                          "date": ev.get("date")}
    _index[sport] = out
    return out


def _find(c: dict, sport: str):
    idx = index(sport)
    hit = idx.get(str(c.get("game_id")))
    if hit or sport != "nfl":
        return hit
    m = [v for v in idx.values() if NFL_ABBR.get(v["away"], v["away"]) == c.get("away")
         and NFL_ABBR.get(v["home"], v["home"]) == c.get("home")]
    return max(m, key=lambda v: v["date"] or "") if m else None


def enrich(cards: list, sport: str) -> None:
    """Adds c['mline'] (book, ours, value side, winner) to each card that has a projection."""
    for c in cards:
        if c.get("mline") is not None:
            continue
        if sport in ("nhl", "mlb"):
            p = c.get("p_home")
            hm, am = c.get("home_ml"), c.get("away_ml")
        else:
            if c.get("proj_home") is None or sport not in MARGIN_SD:
                continue
            p = _phi((float(c["proj_home"]) - float(c["proj_away"])) / MARGIN_SD[sport])
            hit = _find(c, sport)
            hm, am = (hit["home_ml"], hit["away_ml"]) if hit else (None, None)
        if p is None:
            continue
        m = {"p_home": p, "fair_home": fair(p), "fair_away": fair(1 - p), "home_ml": hm, "away_ml": am}
        if hm is not None and am is not None:
            ph, pa = _prob(hm), _prob(am)
            pb = ph / (ph + pa)
            side = "home" if p > pb else "away"
            pv, odds = (p, hm) if side == "home" else (1 - p, am)
            win = odds / 100 if odds > 0 else 100 / -odds
            pw = 1 / (1 + math.exp(-((1 - WINNER_MODEL_WEIGHT) * _lg(pb) + WINNER_MODEL_WEIGHT * _lg(p))))
            m.update(p_book=pb, value_side=side, value_odds=odds, value_gap=round(100 * abs(p - pb), 1),
                     value_ev=round(pv * win - (1 - pv), 3), p_winner_home=pw)
        else:
            m["p_winner_home"] = p
        m["winner"] = "home" if m["p_winner_home"] >= 0.5 else "away"
        c["mline"] = m

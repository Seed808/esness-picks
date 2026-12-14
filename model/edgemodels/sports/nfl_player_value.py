"""
NFL non-QB injury adjustment for the game line (QBs are handled by the QB adjustment).

Who is out: nfl_injuries.Availability (official report: Out/Doubtful -> 0, Questionable -> measured active rate,
IR / cut / traded -> 0).

What a player is worth: a full-time starter's points per game by position (POS_POINTS, set by us Dec 14, 2026;
not fitted to results) times his share of his team's snaps over the team's last 4 games, counting games he
missed as 0. A player who has already been out for weeks has a small share, because the team ratings already
reflect playing without him. Offensive losses lower that team's projected score; defensive losses raise the
opponent's. Each side is capped at CAP points per team.

Snap shares: nflverse snap_counts_{season}.parquet (pfr_player_id), joined to the weekly roster's pfr_id.
"""
from __future__ import annotations

import pandas as pd

POS_POINTS = {
    "WR": 0.7, "TE": 0.5, "RB": 0.5, "HB": 0.5, "FB": 0.1,
    "T": 0.6, "G": 0.35, "C": 0.4, "OL": 0.4,
    "DE": 0.5, "DT": 0.35, "NT": 0.35, "DL": 0.4, "LB": 0.3, "CB": 0.5, "S": 0.35, "DB": 0.35,
}
OFFENSE = {"WR", "TE", "RB", "HB", "FB", "T", "G", "C", "OL"}
CAP = 3.0
WINDOW = 4


class PlayerValue:
    def __init__(self, snaps: pd.DataFrame, ros: pd.DataFrame):
        s = snaps[snaps["game_type"] == "REG"] if "game_type" in snaps else snaps
        self.snaps = s
        r = ros.dropna(subset=["pfr_id"])
        self.pfr_to_gsis = dict(zip(r["pfr_id"], r["gsis_id"]))

    def team_values(self, team: str, week: int) -> list[dict]:
        """[{pfr, gsis, name, pos, side, share, value}] for players on `team` in its last WINDOW games before week."""
        s = self.snaps[(self.snaps["team"] == team) & (self.snaps["week"] < week)]
        weeks = sorted(s["week"].unique())[-WINDOW:]
        if not weeks:
            return []
        s = s[s["week"].isin(weeks)]
        out = []
        for pid, g in s.groupby("pfr_player_id"):
            pos = str(g["position"].iloc[-1])
            if pos not in POS_POINTS:
                continue
            side = "off" if pos in OFFENSE else "def"
            col = "offense_pct" if side == "off" else "defense_pct"
            share = float(g[col].fillna(0).sum()) / len(weeks)       # missed games count as 0
            if share <= 0:
                continue
            out.append({"pfr": pid, "gsis": self.pfr_to_gsis.get(pid), "name": str(g["player"].iloc[-1]), "pos": pos,
                        "side": side, "share": round(share, 2), "value": POS_POINTS[pos] * share})
        return out

    def game_adjustment(self, team: str, week: int, avail: dict) -> dict:
        """avail: {gsis_id: P(active)} for this team (Availability.for_team). Returns points lost by this team's
        offense ('off') and defense ('def'), and the players counted."""
        lost = {"off": 0.0, "def": 0.0}
        rows = []
        for p in self.team_values(team, week):
            pa = avail.get(p["gsis"], 1.0) if p["gsis"] else 1.0
            if pa >= 1.0:
                continue
            pts = p["value"] * (1 - pa)
            lost[p["side"]] += pts
            rows.append({**p, "p_active": round(pa, 2), "points": round(pts, 2)})
        return {"off": round(min(lost["off"], CAP), 2), "def": round(min(lost["def"], CAP), 2),
                "players": sorted(rows, key=lambda x: -x["points"])}

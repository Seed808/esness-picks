"""
Save ESPN's pregame Matchup Predictor (BPI win chance) for college basketball games starting in the next 30 hours,
once per game per Hawaii day, to data/espn/cbb/predictor.csv. ESPN drops the predictor once a game is over, so it
has to be collected beforehand; it is saved for testing alongside our ratings (not used for picks yet).
"""
import csv, os, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests

H = {"User-Agent": "Mozilla/5.0 (personal sports model)"}
B = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
OUT = Path(__file__).resolve().parents[1] / "data" / "espn" / "cbb" / "predictor.csv"
COLS = ["game_id", "hst_day", "fetched_at", "kickoff_utc", "home_id", "away_id", "home_pct"]


def main():
    now = datetime.now(timezone.utc)
    day = (now - timedelta(hours=10)).strftime("%Y-%m-%d")
    have = set()
    if OUT.exists():
        with OUT.open() as f:
            have = {(r["game_id"], r["hst_day"]) for r in csv.DictReader(f)}
    rows = []
    for k in (0, 1):
        d = (now - timedelta(hours=10) + timedelta(days=k)).strftime("%Y%m%d")
        try:
            evs = requests.get(f"{B}/scoreboard", params={"dates": d, "groups": "50", "limit": "400"}, headers=H,
                               timeout=30).json().get("events", [])
        except Exception as ex:
            print("scoreboard", d, ex)
            continue
        for ev in evs:
            ko = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
            st = ((ev.get("status") or {}).get("type") or {}).get("state")
            if st != "pre" or ko - now > timedelta(hours=30) or (str(ev["id"]), day) in have:
                continue
            try:
                p = requests.get(f"{B}/summary", params={"event": ev["id"]}, headers=H, timeout=30).json().get("predictor")
            except Exception:
                continue
            if not p:
                continue
            rows.append([ev["id"], day, now.isoformat(timespec="minutes"), ev["date"], p["homeTeam"]["id"],
                         p["awayTeam"]["id"], p["homeTeam"].get("gameProjection")])
            have.add((str(ev["id"]), day))
            time.sleep(0.15)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with OUT.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLS)
        w.writerows(rows)
    print(f"predictor: {len(rows)} games saved")


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:                      # never fail the collector
        print("predictor:", type(ex).__name__, ex)

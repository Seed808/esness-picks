"""Is ESPN's predictor (BPI) present in the summary for upcoming college basketball games?"""
import json, requests
from datetime import datetime, timedelta, timezone
H = {"User-Agent": "Mozilla/5.0 (personal sports model research)"}
B = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
d = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y%m%d")
evs = requests.get(f"{B}/scoreboard", params={"dates": d, "groups": "50", "limit": "400"}, headers=H, timeout=30).json().get("events", [])
print("upcoming events", d, len(evs))
n = 0
for ev in evs[:8]:
    s = requests.get(f"{B}/summary", params={"event": ev["id"]}, headers=H, timeout=30).json()
    p = s.get("predictor")
    n += p is not None
    print(ev["name"], "| predictor:", json.dumps(p)[:300])
print("with predictor:", n, "of", min(8, len(evs)))

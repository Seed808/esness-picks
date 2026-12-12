"""Does ESPN's game summary carry its pregame predictor (BPI) for finished college basketball games?"""
import json, requests
H = {"User-Agent": "Mozilla/5.0 (personal sports model research)"}
B = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
sb = requests.get(f"{B}/scoreboard", params={"dates": "20261205", "groups": "50", "limit": "400"}, headers=H, timeout=30).json()
evs = sb.get("events", [])
print("events on Dec 5:", len(evs))
for ev in evs[:4]:
    s = requests.get(f"{B}/summary", params={"event": ev["id"]}, headers=H, timeout=30).json()
    print(ev["name"], "| keys:", [k for k in s.keys()])
    print("  predictor:", json.dumps(s.get("predictor"))[:400])
    pc = s.get("pickcenter") or []
    print("  pickcenter:", json.dumps(pc[:1])[:300])
    print("  winprobability first:", json.dumps((s.get("winprobability") or [None])[0])[:200])

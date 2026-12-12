"""Check which Torvik T-Rank files are reachable (current season and dated archive). Prints status and a sample."""
import gzip, requests
H = {"User-Agent": "Mozilla/5.0 (personal sports model research)"}
for u in ["https://barttorvik.com/2027_team_results.csv", "https://barttorvik.com/2027_team_results.json",
          "https://barttorvik.com/timemachine/team_results/20261201_team_results.json.gz",
          "https://barttorvik.com/2027_super_sked.csv", "https://barttorvik.com/2026_team_results.csv"]:
    try:
        r = requests.get(u, headers=H, timeout=30)
        body = r.content
        if u.endswith(".gz") and r.ok:
            try:
                body = gzip.decompress(body)
            except OSError:
                pass
        txt = body[:300].decode("utf-8", "replace").replace("\n", " | ")
        print(f"{r.status_code} {len(body):>9} {u}\n    {txt}")
    except Exception as ex:
        print(f"ERR {u}: {ex}")

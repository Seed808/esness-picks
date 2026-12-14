"""Check the ESPN box-score reader for NBA prop results against sportsdataverse for one finished game."""
import sys, tempfile, pandas as pd, requests, io
sys.path.insert(0, "model")
from edgemodels.props import board_props as BP
gid = "401910090"
a = BP.espn_nba_box(tempfile.mkdtemp(), gid)
print("ESPN players with stats:", len(a))
b = pd.read_parquet(io.BytesIO(requests.get("https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_2027.parquet", timeout=60).content))
s = BP.nba_actual(b, gid)
print("sportsdataverse players:", len(s))
diff = [k for k in s if k in a and s[k] != a[k]]
print("same players:", len(set(a) & set(s)), "mismatches:", len(diff), diff[:3])
for k in list(a)[:3]:
    print(k, a[k], s.get(k))

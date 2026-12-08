"""
Slim the cfbfastR college play-by-play (sportsdataverse release, ~120 MB, 360 columns) to the columns the model reads,
matching the schema of model/data_static/ncaaf/play_by_play_{year}.parquet.

  python scripts/slim_cfb_pbp.py FULL.parquet OUT.parquet [TEMPLATE.parquet]

Postseason games (bowls, CFP) restart at week 1 in the source; here they become week POST_OFFSET + week, so the
model's "plays before week w" never mixes bowls into the regular season. Preseason rows are dropped.
"""
import sys
import pandas as pd
import pyarrow.parquet as pq

POST_OFFSET = 16

src, dst = sys.argv[1], sys.argv[2]
tmpl = sys.argv[3] if len(sys.argv) > 3 else src.replace("play_by_play", "play_by_play")
schema = pq.read_schema(tmpl)
cols = [c for c in schema.names if not c.startswith("__")]
d = pd.read_parquet(src)
st = d["season_type"].astype(str).str.lower() if "season_type" in d else pd.Series("regular", index=d.index)
d = d[~st.str.startswith("pre")].copy()
post = st.loc[d.index].str.startswith("post")
if post.any():
    d.loc[post, "week"] = d.loc[post, "week"].astype(int) + POST_OFFSET
d = d[[c for c in cols if c in d.columns]]
for c in d.columns:                          # same types as the file the model was built on
    t = schema.field(c).type
    try:
        if str(t) in ("int32", "int64"):
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(str(t))
        elif str(t) == "double":
            d[c] = pd.to_numeric(d[c], errors="coerce").astype("float64")
    except Exception:
        pass
d.to_parquet(dst, index=False)
print(f"{len(d)} plays, weeks {sorted(d['week'].unique().tolist())}")

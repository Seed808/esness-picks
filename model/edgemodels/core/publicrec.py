"""
What the public site shows of our record: the current week only. Season and overall records stay in the ledger
(model/ledger/) and are not published, unless SHOW_SEASON_RECORD=1 is set for a build.

  week        NFL: Tuesday through Monday (a Monday night game belongs to its week). Every other sport: Monday
              through Sunday. Days are Hawaii dates.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

SHOW_SEASON = os.environ.get("SHOW_SEASON_RECORD") == "1"
LOCKS = {"nfl": "nfl_locks.csv", "ncaaf": "ncaaf_locks.csv", "nba": "nba_locks.csv", "cbb": "cbb_locks.csv",
         "nhl": "nhl_locks.csv", "mlb": "mlb_locks.csv"}
ML = {"nhl", "mlb"}
# sports whose record picks are paused (Dec 11, 2026): the site shows "Paused" instead of any record numbers
PAUSED: set = set()           # Dec 15, 2026: all sports live again
PAUSE_NOTE = "Picks paused while the model is rebuilt. Projections only; picks return when a new version beats the book in testing."


def hst_today(now) -> date:
    return (pd.Timestamp(now) - pd.Timedelta(hours=10)).date()


def week_bounds(sport: str, now) -> tuple[date, date]:
    d = hst_today(now)
    start = d - timedelta(days=(d.weekday() - 1) % 7 if sport == "nfl" else d.weekday())
    return start, start + timedelta(days=6)


def game_day(s: str, now) -> date | None:
    """'Friday, December 11' -> a date; the year is this one, or last year for a date well ahead of today."""
    today = hst_today(now)
    try:
        d = datetime.strptime(f"{str(s).split(', ', 1)[-1]} {today.year}", "%B %d %Y").date()
    except ValueError:
        return None
    return d.replace(year=d.year - 1) if d > today + timedelta(days=60) else d


def week_rows(df: pd.DataFrame, sport: str, now) -> pd.DataFrame:
    if df is None or not len(df) or "date" not in df:
        return pd.DataFrame(columns=list(df.columns) if df is not None else [])
    a, b = week_bounds(sport, now)
    days = df["date"].map(lambda s: game_day(s, now))
    return df[days.map(lambda d: d is not None and a <= d <= b)]


def tally(df: pd.DataFrame) -> tuple[int, int, int]:
    r = df["result"] if len(df) and "result" in df else pd.Series(dtype=str)
    return int((r == "WIN").sum()), int((r == "LOSS").sum()), int((r == "PUSH").sum())


def week_label(sport: str, now) -> str:
    a, b = week_bounds(sport, now)
    return f"{a:%a %b %-d} – {b:%a %b %-d}"


def graded(ledger_dir: Path, sport: str):
    from .ledger import Ledger
    p = Path(ledger_dir) / LOCKS[sport]
    if not p.exists():
        return pd.DataFrame(columns=["date", "result"])
    led = Ledger(p, extra_cols=["market", "odds"]) if sport in ML else Ledger(p)
    g = led.load_graded()
    return g if len(g) else pd.DataFrame(columns=["date", "result"])


def week_tiles(ledger_dir: Path, now, sports=tuple(LOCKS)) -> dict:
    """{sport: board tile with this week's record}."""
    out = {}
    for sp in sports:
        w = week_rows(graded(ledger_dir, sp), sp, now)
        W, L, P = tally(w)
        out[sp] = {"k": "This week", "v": f"{W}-{L}-{P}", "s": week_label(sp, now), "href": "record.html", "_week": True}
        if sp in PAUSED:
            out[sp] = {"k": "Picks", "v": "Paused", "s": "projections only while the model is rebuilt", "_week": True}
    return out


def side_tiles(ledger_dir: Path, now, sport: str) -> list[dict]:
    """This week's over/under and first-line tiles (shown for reference, not part of the pick record)."""
    out = []
    if sport in PAUSED:
        return out
    for fname, label in (("totals", "Over/under this week"), ("firstline", "First line this week")):
        f = Path(ledger_dir) / f"{fname}_{sport}.csv"
        if not f.exists():
            continue
        t = week_rows(pd.read_csv(f), sport, now)
        W, L, P = tally(t)
        out.append({"k": label, "v": f"{W}-{L}-{P}", "s": "for reference, not in the pick record", "href": f"{fname}.html"})
    return out


def is_record_tile(t: dict) -> bool:
    href = str(t.get("href", "")).split("/")[-1]
    k = str(t.get("k", "")).lower()
    return href in ("record.html", "firstline.html", "totals.html") or any(w in k for w in ("record", "replay", "locked"))


def _table(rows: pd.DataFrame, cols: list[tuple[str, str]], names: dict) -> str:
    from .. import site
    if not len(rows):
        return '<p class="note">No graded games yet this week.</p>'
    head = "".join(f"<th>{site.e(h)}</th>" for _, h in cols)
    body = ""
    for r in rows.to_dict("records"):
        tds = ""
        for c, _ in cols:
            v = r.get(c, "")
            if c in ("away", "home"):
                v = names.get(v, v)
            if isinstance(v, float):
                v = f"{v:g}"
            cls = f' class="res-{v}"' if c == "result" and v in ("WIN", "LOSS", "PUSH") else ""
            tds += f"<td{cls}>{site.e('' if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))}</td>"
        body += f"<tr>{tds}</tr>"
    return f'<div class="tbl"><table><tr>{head}</tr>{body}</table></div>'


def publish_week_pages(out: Path, ledger_dir: Path, now, names_by_sport: dict) -> None:
    """Replace each sport's record, first-line and over/under pages with this week only."""
    from .. import site
    for sp in LOCKS:
        d = Path(out) / sp
        if not d.exists():
            continue
        names = names_by_sport.get(sp, {})
        lab = site.SPORT_NAMES.get(sp, (sp.upper(), ""))[0]
        if sp in PAUSED:
            body = (f'<p><a href="index.html">Back to the board</a></p><h1>{site.e(lab)}: picks paused</h1>'
                    f'<p class="lede">{site.e(PAUSE_NOTE)}</p>')
            for fname in ("record", "firstline", "totals"):
                if fname == "record" or (d / f"{fname}.html").exists():
                    site.write(out, f"{sp}/{fname}.html", site.page(f"{lab}: picks paused", body, 1, sp))
            continue
        w = week_rows(graded(ledger_dir, sp), sp, now)
        w = w[w["result"].isin(["WIN", "LOSS", "PUSH"])] if len(w) else w
        W, L, P = tally(w)
        cols = [("date", "Date"), ("away", "Away"), ("home", "Home"), ("pick", "Pick"),
                ("odds" if sp in ML else "pick_line", "Price" if sp in ML else "Line"), ("edge", "Gap"),
                ("away_score", "Away score"), ("home_score", "Home score"), ("result", "Result")]
        body = (f'<p><a href="index.html">Back to the board</a></p><h1>{site.e(lab)} record: this week</h1>'
                f'<p class="lede">{site.e(week_label(sp, now))}. Every pick locked before kickoff and graded after the final.</p>'
                f'<div class="tiles"><div class="tile"><span class="k">This week</span><span class="v">{W}-{L}-{P}</span>'
                f'<span class="s">{W + L + P} graded</span></div></div>' + _table(w, cols, names))
        site.write(out, f"{sp}/record.html", site.page(f"{lab} record this week", body, 1, sp))
        for fname, title, cols2 in (
                ("firstline", "first-line picks", [("date", "Date"), ("away", "Away"), ("home", "Home"), ("pick", "Pick"),
                                                   ("pick_line", "First line"), ("result", "Result")]),
                ("totals", "over/under leans", [("date", "Date"), ("away", "Away"), ("home", "Home"), ("lean", "Lean"),
                                               ("book_total", "Book"), ("model_total", "Ours"), ("final_total", "Final"),
                                               ("result", "Result")])):
            f = Path(ledger_dir) / f"{fname}_{sp}.csv"
            if not (d / f"{fname}.html").exists():
                continue
            t = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["date", "result"])
            t = week_rows(t, sp, now)
            t = t[t["result"].isin(["WIN", "LOSS", "PUSH"])] if len(t) else t
            W2, L2, P2 = tally(t)
            b2 = (f'<p><a href="index.html">Back to the board</a></p><h1>{site.e(lab)} {title}: this week</h1>'
                  f'<p class="lede">{site.e(week_label(sp, now))}. Shown for reference; not part of the pick record.</p>'
                  f'<div class="tiles"><div class="tile"><span class="k">This week</span><span class="v">{W2}-{L2}-{P2}</span></div></div>'
                  + _table(t, cols2, names))
            site.write(out, f"{sp}/{fname}.html", site.page(f"{lab} {title} this week", b2, 1, sp))

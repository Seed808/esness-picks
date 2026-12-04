# TheEsness Predictions

Model lines vs the sportsbook for NFL, college football, NBA, college basketball and NHL (MLB in season):
play-by-play efficiency ratings, adjusted for schedule, turned into projected scores and compared with the line.
Picks update until kickoff; the last version before kickoff is graded and kept in the hash-chained files in
`model/ledger/`.

One workflow (`.github/workflows/cycle.yml`) runs every 30 minutes from 5 AM to 10 PM Hawaii time. Collected
data is kept in the Actions cache, not in the repository; only the pick ledger is committed.

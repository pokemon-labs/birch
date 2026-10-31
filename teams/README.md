# Team pools

Birch's own teams; hoenn's sample teams are `~/hoenn/teams/ou/`.

- `ladder/`: pools the Showdown bots draw from (`birch/play/showdown.py --teams`, a line per team: its
  name, a tab, the packed team; `.txt` is the same teams as Showdown exports).
  - `hank.tsv`, `hank.txt`: 87 Gen 3 OU teams (deduplicated, unfinished and invalid teams removed),
    glegle merchant's pool and the axcs2b exploiter's.
- `selfplay/`: the self-play training corpus.
  - `adv_ou_teams_showdown.txt`: 4,863 Gen 3 OU teams in Showdown's teambuilder backup format
    (`train.py`'s team files), exported 2026-10-23. `README.md` is the export's own; its CSV and JSON
    files aren't kept here.

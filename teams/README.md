# Team pools

Birch's own teams; hoenn's sample teams are `~/hoenn/teams/ou/`.

- `ladder/`: pools the Showdown bots draw from (`python/play/showdown.py --teams`, a line per team: its
  name, a tab, the packed team; `.txt` is the same teams as Showdown exports).
  - `hank.tsv`, `hank.txt`: 87 Gen 3 OU teams (deduplicated, unfinished and invalid teams removed),
    glegle merchant's pool and the axcs2b exploiter's.
- `cringe.txt`: 136 Gen 3 OU teams heavy on jank (Shedinja, deep-tier species, gimmick sets; the
  user's, 2026-11-07), Showdown exports; the ax2000 exploiter's pool (`tools/box/run_ax2000.sh`).
- `selfplay/`: the self-play training corpus.
  - `adv_ou_teams_showdown.txt`: 4,863 Gen 3 OU teams in Showdown's teambuilder backup format
    (`train.py`'s team files), exported 2026-10-23. `README.md` describes it.

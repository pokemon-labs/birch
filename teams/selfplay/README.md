# ADV OU team corpus

4,863 Gen 3 OU (`gen3ou`) teams, 29,178 Pokemon sets. Exported 2026-10-23.

This is the team pool used for self-play training and for test opponents. Every team is a complete
export (six Pokemon, four moves each, item, ability and EVs) that passed Pokemon Showdown's `gen3ou`
validator when it was admitted; see the notes at the end for the one team today's validator rejects
over nickname length. Duplicates were removed by content (same Pokemon, items,
abilities and moves), except for promoted variants that differ only in spreads or lead order.
51 draft-league builds that sit in the same folder are left out (4,914 files in total).

Sizes: 4,863 teams of 6.

## File

`adv_ou_teams_showdown.txt` has all teams in Showdown teambuilder backup format. In the Teambuilder,
choose Backup/Restore, paste, then Save. Folders are the source names below. For stats in Python, see
`birch/corpus_stats.py` (`python -m birch.corpus_stats`).

## Sources

| Folder | Where the teams came from | Teams |
|---|---|---|
| `my_teams` | Spreek's teambuilder (my_teams.txt) | 2,862 |
| `collected` | player team dumps (pokepast.es) | 1,423 |
| `candidate_pastes` | Smogon forum pokepastes | 168 |
| `pokepastes` | user-supplied pokepastes | 114 |
| `qualified` | promoted tested variants | 296 |

Teams from public pastes belong to their authors.

## Notes

- 248 exports were saved from a newer Showdown builder and carry `Tera Type:` lines. Gen 3 ignores them.
- Team `my_teams/tour teams-G2 vs Icy` has nicknames over Showdown's current 18-character limit, so
  Showdown's validator rejects it until they are shortened. The sets themselves are legal.

Most common species (share of teams): Tyranitar 62%, Swampert 39%, Metagross 38%, Skarmory 36%, Salamence 33%, Blissey 29%, Zapdos 28%, Jirachi 27%, Suicune 25%, Gengar 24%, Celebi 22%, Claydol 22%.

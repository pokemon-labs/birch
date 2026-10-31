# ADV OU team corpus

4,863 Gen 3 OU (`gen3ou`) teams, 29,178 Pokemon sets. Exported 2026-10-23.

This is the team pool used for self-play training and for test opponents. Every team is a complete
export (six Pokemon, four moves each, item, ability and EVs) that passed Pokemon Showdown's `gen3ou`
validator when it was admitted; see the notes at the end for the one team today's validator rejects
over nickname length. Duplicates were removed by content (same Pokemon, items,
abilities and moves), except for promoted variants that differ only in spreads or lead order.
51 draft-league builds that sit in the same folder are left out (4,914 files in total).

Sizes: 4,863 teams of 6.

## Files

| File | What it is |
|---|---|
| `adv_ou_teams_showdown.txt` | All teams in Showdown teambuilder backup format. In the Teambuilder, choose Backup/Restore, paste, then Save. Folders are the source names below. |
| `adv_ou_teams.csv` | One row per team: id, name, source, URL, lead, the six species, and the full Showdown export in `showdown_export`. |
| `adv_ou_pokemon_sets.csv` | One row per Pokemon: species, item, ability, nature, EVs, IVs, Hidden Power type, moves. Join to teams on `team_id`. |
| `adv_ou_teams.json` | Everything above in one structured file (`meta` plus a `teams` list, each with parsed `pokemon` and the raw `export`). |

## Sources

| `source` | Where the teams came from | Teams |
|---|---|---|
| `my_teams` | Spreek's teambuilder (my_teams.txt) | 2,862 |
| `collected` | player team dumps (pokepast.es) | 1,423 |
| `candidate_pastes` | Smogon forum pokepastes | 168 |
| `pokepastes` | user-supplied pokepastes | 114 |
| `qualified` | promoted tested variants | 296 |

- `collection`, `source_url`: the player dump and pokepaste a `collected` team came from.
- `found_on`: the Smogon thread or post that linked a `candidate_pastes` paste.
- `notes`: for promoted variants and teams added by hand, why they were added.
- Teams from public pastes belong to their authors; please keep the URLs with them if you pass them on.

## Fields

- `team_id`: first 16 hex digits of the SHA-256 of the normalised export. Two exports share it only if they
  are identical, spreads and move order included. Results from our team harness use the same id.
- `content_key`: SHA-1 of the sorted species/item, ability and move lines. Teams that differ only in EVs,
  IVs, nature or order share it.
- `lead`: the first Pokemon in the export, which is the lead.
- The parsed fields are what Showdown plays, which is not always what the export spells out. EVs not
  listed are 0 and IVs not listed are 31, except that a Pokemon with a Hidden Power type and all-31 IVs
  gets the standard IVs for that type. No nature listed means Serious (neutral).
- `hidden_power` is the Hidden Power type of a Pokemon that has the move (from its IVs, which always
  agree with the type the export states); blank if it does not have the move.
- `species` is the real species; a nickname, if any, is in `nickname`.
- 248 exports were saved from a newer Showdown builder and carry `Tera Type:` lines. Gen 3 ignores
  them; they are kept in the exports so `team_id` stays the same, and left out of the parsed fields.
- Team `eff5ae72ea35d48f` (tour teams/G2 vs Icy) has nicknames over Showdown's current 18-character limit, so
  Showdown's validator rejects it until they are shortened. The sets themselves are legal.

Most common species (share of teams): Tyranitar 62%, Swampert 39%, Metagross 38%, Skarmory 36%, Salamence 33%, Blissey 29%, Zapdos 28%, Jirachi 27%, Suicune 25%, Gengar 24%, Celebi 22%, Claydol 22%.

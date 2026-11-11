# Spread assumptions in the coarse model

The coarse model (`src/model/stats_coarse.hpp`) applies the shared EV
budget across a foe Pokémon's stats after each update's evidence
(`CoarseStats::budget`, run by `CoarseTracker`). On top of that it can give
its bounds under a spread assumption (`SpreadRule`), as a view: the stored
bounds stay under `SpreadRule::none()` (format rules only, sound), and
`CoarseStats::under(rule)` returns a narrowed copy, or nothing when no world
fits the rule. `CoarseStats::strongest(rule)` steps down per Pokémon:
max_ivs, then spent, then none, until a level fits, so one set that breaks
an assumption doesn't cost the others theirs (the user's, 2026-11-10).
Bounds only narrow, so a level that fails for a Pokémon fails for the rest
of the game; nothing needs remembering. The user chose
this layout on 2026-11-10 ("option 1"), over keeping two states updated side
by side or replaying the log under `None`.

| rule | IV floor | EV points spent |
|---|---|---|
| `none()` | 0 | any (≤ 127) |
| `spent()` | 0 | 127 (every EV) |
| `max_ivs()` | 30 (a power 70 Hidden Power allows 30s) | 127 |

`tools/bin/model_view SEED --assume none|spent|max` shows the stat bars
under one. `tests/cpp/check_stats_coarse` reports each rule: the spreads
that fit it (losing one of those is a failure), how the ones that break it
end, and the true key's width under `none()` and the rule.

## Measured (2026-11-10, 200 games on hoenn's teams/ou, seed 1)

Per foe Pokémon with evidence, at the end of its game (2,372):

- `spent`: no narrowing at all (free IVs always make up the total). 24
  break it, none detected or lost.
- `max_ivs`: the true key 25-30% narrower: Atk 39→30%, SpA 31→23%,
  HP×Def 44→35%, HP×SpD 39→31%, Spe 72→50% of its start. 927 break it:
  868 lose the truth unseen, 40 are detected (no world fits), 19 keep it.

## Caveats

- **A broken rule is mostly not detected.** Detection only fires when no
  world fits. When the truth breaks a rule but some other world still
  fits the evidence, the bounds look normal and are wrong. Nothing can
  tell those apart from the truth.
- **Every unseen miss under `max_ivs` came from the Atk IV.** All 868 were
  sets with an Atk IV below 30 (0 on special sets, 2-3 for Hidden Power
  types). 856 lost the truth on Atk only (the rule lifts Atk's floor above
  the true value, with no evidence on Atk). 12 lost it on another stat
  (Spe, SpA, HP×Def) or as well: the Atk points the rule assumes leave too
  little budget for the rest.
- In those teams, 705 of the 712 IVs below 30 are Atk's; 2 Spe, 2 HP, 2 Def,
  1 SpA. A team with low IVs elsewhere would break `max_ivs` the same way.
- `under()` runs the budget pass at query time (one pass ~28 µs, a few to
  a fixpoint).

## Possible plans (not decided)

1. **Atk's floor from the revealed moves.** Players run 0 Atk when the set
   doesn't attack physically. In hoenn's teams/ou (Hidden Power typed by
   its IVs), of 705 sets with an Atk IV below 30, 45 have a physical move
   (Rapid Spin 43, Drill Peck 2); of 1,215 at 30-31, 90 have none. A rule
   with Atk's floor at 30 once a physical attack other than Rapid Spin is
   revealed, and 0 before, would be wrong for 2 of those sets, and before a
   reveal only looser. It needs the KnownSet's moves when `under()` is
   called, and a per-stat floor in `SpreadRule`.
2. **Simpler: Atk always free** (per-stat floor, Atk 0). Loses the Atk
   narrowing on physical attackers.
3. **Drop `spent()`**: it never narrows.
4. **A prior, not a rule.** CLAUDE.md: "A prior never narrows the sets."
   Leave the bounds under `none()` and weight max-IV, full-EV spreads in
   `model/spread_sampler.hpp` (`IvPrior` × `BudgetWeight`), so a broken
   assumption costs probability, not correctness.
5. **What else a detection should do**: today the Pokémon steps down a
   level (`strongest`) and the display says so. Whether a break on one set
   should weaken the rule for the rest of that player's team (a player who
   runs odd IVs once may again) is open.

# Observations: coarse and fine models

Draft, 2026-10-22. The fine model takes every observation the coarse model
does; the fine section lists only what it adds. Items marked (?) are from
memory and need checking against Showdown.

Since 2026-10-22, each log message and the request produce Obs (plain
data), and models update by `model.update(latest_obs, span of previous
obs)`; see CLAUDE.md, "Obs". The rule-out rows below are fine-model rules
over the Obs sequence, not Obs categories: the log has no message for a
missing Leftovers heal.

Open: CLAUDE.md says the two 1-player models differ only in the stat model
and share the observation fields and evidence rules. This split gives the
coarse model positive evidence only and the fine model the rule-outs. Which
holds? And if this one, do cheap rule-outs (Roar working) belong in coarse?

## Coarse model

Positive evidence (something visibly happened and names a value), the
public state, and interval bounds on stats.

| Kind | Observation | Update |
| --- | --- | --- |
| Reveal | Species switches in (also dragged in by Roar or Whirlwind, or the Baton Pass target) | Species, level, gender, shiny, nickname fixed |
| Reveal | Move used | Move is in the set |
| Reveal | Move announced before it lands: Focus Punch focus, the charge turn of Solar Beam, Dig, Fly, Dive, Sky Attack, Razor Wind, Skull Bash | Move is in the set |
| Reveal | Move named in a `cant` message (Disable, Taunt, Imprison) | Move is in the set |
| Reveal | Sleep Talk calls a move | Called move is in the set (unlike Metronome, Mirror Move, Assist, Nature Power) |
| Reveal | Item announced: Leftovers, Shell Bell, berry eaten, White Herb, Mental Herb, Focus Band | Item is a singleton; consumed items leave the current item empty |
| Reveal | Ability announced on switch-in: Intimidate, Drizzle, Drought, Sand Stream, Trace | Ability is a singleton |
| Reveal | Ability announced on contact: Static, Flame Body, Poison Point, Effect Spore, Cute Charm, Rough Skin | Ability is a singleton |
| Reveal | Ability announced as an absorb or immunity: Volt Absorb, Water Absorb, Flash Fire, Levitate, Wonder Guard, Soundproof | Ability is a singleton |
| Reveal | Ability announced as a block: Sturdy, Clear Body, White Smoke, Hyper Cutter, Keen Eye, Insomnia, Vital Spirit, Own Tempo, Oblivious, Inner Focus, Suction Cups, Sticky Hold | Ability is a singleton |
| Reveal | Ability shown over time: Speed Boost, Rain Dish, Shed Skin, Truant, Liquid Ooze, Synchronize, Color Change, Forecast | Ability is a singleton |
| Reveal | Hidden Power hits with a shown effectiveness | Hidden Power type narrows |
| Transfer | Trick | Both items revealed and swapped |
| Transfer | Thief, Covet, Knock Off | Item revealed; the current item changes |
| Transfer | Recycle | Eaten berry comes back |
| Transfer | Skill Swap, Role Play, Trace | Current ability changes (?) whether Gen III Showdown names the abilities on Skill Swap |
| Transfer | Transform | User copies the target's moves at 5 PP, its stats except HP, ability and types |
| Transfer | Baton Pass | Boosts, Substitute, Leech Seed, confusion and Mean Look carry over |
| Request | Our move costs 2 PP | Foe has Pressure (the split view hides the message) |
| Request | We're `trapped` with no visible cause | Foe's ability is in {Shadow Tag, Arena Trap, Magnet Pull if we're Steel} |
| Request | Our move is blocked by Imprison | Foe knows that move |
| Stats | Damage the foe deals us (exact HP from the request) | Interval bounds on the foe's attacking stat |
| Stats | Damage we deal the foe (as a percent) | Interval bounds on the foe's HP and Def or SpD |
| Stats | Move order | Interval bound on Speed |
| Public state | Sleep, Toxic counter, freeze | Counters and durations in the template |
| Public state | Weather, Reflect, Light Screen, Safeguard, Mist, Spikes | Field and side conditions with their durations |
| Public state | Perish, Encore, Disable, Taunt, Yawn, Uproar, Wish, Future Sight, Doom Desire | Volatile timers |
| Public state | Stockpile, Rollout, Ice Ball, Fury Cutter, Rage, Thrash, Outrage, Petal Dance, Bide | Multi-turn move state |
| Public state | Mean Look, Spider Web, Block, Wrap and friends, Ingrain | Trapping state and counters |
| Public state | PP spent, Spite (amount shown), Leppa, Mystery Berry, Grudge | PP interval per slot |
| Public state | Faints, team size | Party count |
| Meta | A value `Competitive` excludes shows up | Rebuild from stored observations under `None` |

## Fine model

Everything above, plus rule-outs from what didn't happen, exact stat
evidence over the t sets, team-wide joint constraints, and retroactive
evidence.

| Kind | Observation | Update |
| --- | --- | --- |
| Rule-out | Damaged and below full at end of turn, no Leftovers heal | Not Leftovers |
| Rule-out | No Intimidate, weather or Trace on switch-in | Not that ability |
| Rule-out | A berry's trigger is reached with no berry (status without Lum, HP below a pinch threshold) | Not that berry |
| Rule-out | A status lands | Not Immunity, Limber, Insomnia, Vital Spirit, Water Veil, Magma Armor, Own Tempo or the like |
| Rule-out | A stat drop lands | Not Clear Body, White Smoke or Hyper Cutter |
| Rule-out | The foe changes moves without Encore | Not Choice Band (as the starting item, unless Tricked in) |
| Rule-out | Roar works; Trick, Thief or Knock Off works | Not Suction Cups; not Sticky Hold |
| Rule-out | A sound move lands; an OHKO move lands | Not Soundproof; not Sturdy |
| Rule-out | An Electric, Water or Fire move does damage | Not Volt Absorb, Water Absorb or Flash Fire |
| Rule-out | The foe's Imprison fails | Foe shares none of our moves |
| Rule-out | The foe's Mimic or Sketch on our move fails with no public cause | Foe already knows that move |
| Rule-out | Struggle with no lock possible | Every unseen move was blocked (Taunt, our Imprison) or there are none (Torment) |
| Exact stats | Exact-HP events against the percent bar: Seismic Toss, Night Shade, Sitrus (30 HP) and Oran (10 HP) (?), Substitute, Wish, Rest, Belly Drum, Pain Split, Endeavor, Super Fang | Max HP narrowed exactly |
| Exact stats | Fraction-of-HP chip: Leftovers, Spikes, sand, hail, poison, burn, Toxic, Leech Seed, Curse, Nightmare | Carried into the `as_defender` HP chain |
| Exact stats | HP that depends on damage dealt: Shell Bell (1/8), drain moves, recoil, Struggle recoil | Ties the damage to an HP change |
| Exact stats | Damage, carried over the t sets per `StatKey` | `as_attacker`, `as_defender` on the exact feasible sets |
| Exact stats | Confusion self-hit | Atk and Def read together (boundary nature + on one, − on the other) |
| Exact stats | Power that depends on hidden values: Flail, Reversal, Eruption, Water Spout (exact HP); Return, Frustration (happiness) | Ties HP or happiness to the damage |
| Exact stats | Damage modifiers: Guts, Marvel Scale, Thick Fat, Huge Power, Pure Power, Hustle, Choice Band, type items, species items | Restriction loop clears the item or ability when no spread fits |
| Exact stats | Substitute breaks | Damage ≥ the Substitute's HP |
| Exact stats | Explosion halves the target's Def | Changes the defender's read on that hit |
| Exact stats | Future Sight, Doom Desire land | Damage from stats at use or at hit (?) |
| Team | Species Clause | Unrevealed species differ from the revealed ones |
| Team | Assist calls a move | Some teammate knows it |
| Team | Beat Up hits | Hit count and each teammate's base Atk |
| Team | Heal Bell, Aromatherapy | Whole party cured, unrevealed Pokémon included |
| Team | Natural Cure | Status gone when that Pokémon next appears (?) whether Showdown announces it |
| Team | Baton Pass Clause | Correlates the side's sets |
| Team | The foe's Imprison succeeds | At least one move is shared |
| Team | Conversion's type | Some move of that type is in the set |
| Retroactive | Sleep attempts while Early Bird is undecided | Stored as attempts; the wake-up turn is computed once the ability is fixed |
| Retroactive | Hits taken before Knock Off, Trick or an eaten berry | Credited to the starting item |
| Retroactive | Evidence from before Skill Swap, Role Play or Transform | Credited to the right Pokémon's base fields |
| Retroactive | Hits under a weather or screen of uncertain duration | Resolved once the duration is fixed |
| Retroactive | Struggle on a seen move | Ties the move to its slot's PP |

Left out on purpose: statistical evidence (Static not triggering, Quick
Claw, Bright Powder, King's Rock, Scope Lens, Serene Grace, the foe's
choices). It belongs to the belief net, not to either model.

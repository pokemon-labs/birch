# Building a battle for rollouts (the user's plan, 2026-10-28; draft)

Context for the next step after `src/determinizer.hpp`: turn one
determinization into a hoenn `Battle` + `Durations` that Ataraxos rollouts can
play from. The determinizer picks a pool team for the foe; this builds the world.

The world may be fictional (a pool team the foe isn't playing, rough stats),
but it must be **playable** (passes `valid()`, and hoenn's mechanics never
reach a state their invariants don't allow, from any choices) and **sound**
(it agrees with everything the player knows: the public history, and the
player's own side exactly as the request shows it).

## The plan

Both sides are built the same way (the user's, 2026-10-28): from a **copy of
the player's `Bookkeeping`** (`battle`, `durations`, `result`, `sets`) and, per
side, a **`Team`** with its `Match` (`match.set[i]`: the team's set for
bookkeeping's Pokémon i). The foe's team is the determinizer's draw; **ours is
our real team**, so our `Match` is at distance 0 and every set is the truth.
Then for each Pokémon:

1. **Species**: a revealed one stays; an unrevealed slot (`UNKNOWN`) takes a
   set from the team that no revealed Pokémon matched (`match` already
   hands these out).
2. **Stats**: from the species' base stats and the set's IVs, EVs and
   nature, at the level the log shows. No fitting to the damage in the log.
3. **Moves**: in the **set's order**. A set move bookkeeping has seen keeps
   bookkeeping's PP (matched by ID, Hidden Power by any type); an unseen one
   is at max PP. A revealed move the set lacks (the foe only, distance > 0)
   takes the slot of a set move not seen, at bookkeeping's PP.
4. **HP**: exact where the view shows it, else the percent turned into some
   exact HP (below).
5. **Status**: exact from the log; the sleep counter from `Durations`.
6. **Item, ability, nature, gender, Hidden Power, happiness**: known → keep;
   else the set's (below).

How bookkeeping is updated: one `Bookkeeping` per stream, updated in place:
`obs = split(bytes)`, `bk.update(obs, history)`, `history.push_back(obs)`;
copy it to branch.

### Why our side works the same way

Our log numbers our Pokémon by party position, and the true team is in party
order, so every Pokémon fits its own set and `match`'s leftovers fall to the
unrevealed positions in order: `match.set` is the identity. Then each step
gives the truth: species, stats, item, ability, nature, moves and their order
(the set's order is ours), Hidden Power typed, exact HP (our view shows it),
and `order` (bookkeeping follows our switches). What's left off on our side is
what's off on every side: the hidden counters (resampled, below), PP into a
foe's unshown Pressure, sleep under Early Bird, and the untracked volatiles
("Doesn't work yet").

Choice indices are slots (`Choice::move(1-4)`, `Choice::swap(2-6)`), so this
matters: Ataraxos's Q is per real choice, and a world's "move 2" or "switch 3"
must be the real one. The set's move order and bookkeeping's `order` make it
so; bookkeeping's own move numbering (by appearance) would not.

## Playable: what `valid()` and the mechanics need

From hoenn's `data.hpp`. Each line is a rule the builder must keep.

- **No sentinel survives.** `UNKNOWN` species, `UNKNOWN_ITEM`,
  `UNKNOWN_ABILITY`, `UNKNOWN_MOVE` are out of range for `valid()`.
  `Ability::None` on an active (Skill Swap's or Transform's unnamed ability)
  passes `valid()` but is a fiction the mechanics never make: fill it with the
  ability it came from (the other active's built ability: after Skill Swap,
  the other Pokémon's own; after Transform, the target's).
- **Pokémon.** `level` 1-100; `stats.hp` > 0; `1 ≤ hp ≤ stats.hp` if alive,
  0 if fainted; `personality` = the log's gender (else the set's) and the
  set's nature; `hidden_power` 30-70 and `hidden_power_type` Fighting..Dark,
  from the set's IVs (`hoenn::hidden_power`), whether or not it knows the
  move; a Hidden Power slot becomes the typed move; empty move slots are
  `None` with 0 PP; types are the species' unless the log changed them
  (Color Change, Conversion: bookkeeping's). A team shorter than 6 leaves
  `Species::None` slots, all zero.
- **Side.** `order` a permutation with a Pokémon in SLOT 1; `status_counter`
  consistent with the active's status (asleep: ≤ `MAX_SLEEP` − 1; else
  nonzero only if badly poisoned); `future_sight` with its move;
  `attract_source` ≤ 6.
- **Active.** A non-transformed active's `stats` (atk..spd), `moves`,
  `species`, `hidden_power*` are copied from its built party Pokémon, as
  switch-in does, and its `ability` is the party one unless the log shows
  another now; its types are bookkeeping's. Mimic slots (`mimicked`) keep
  bookkeeping's move and PP, moved to the same slot the set's order gives the
  move Mimic replaced. A transformed active takes the target's built `stats`,
  `species`, types, `hidden_power*` and moves at min(max, 5) PP (bookkeeping's
  for the seen ones); its HP stays its own.
- **Volatiles.** `kind` ≥ `Recharge` only with `locked_move`; `lock` in the
  kind's range; `lock_on` with `lock_on_target`; the counter ranges.
  Bookkeeping leaves `kind`, `lock`, `locked_move`, `choice_move` and the
  last-move fields at 0, which is valid (`Kind::None`, unlocked); it's
  unsound, not unplayable ("Doesn't work yet").
- **Hidden counters.** `randomize_hidden` resamples only counters already
  nonzero in the battle, so the builder sets `status = slp(1)` for a non-Rest
  sleep with a nonzero count, and 1 in `confusion`, `disable_timer`,
  `encore_timer`, `wrapped` and an Uproar or Thrash `lock` where the
  `Durations` count is nonzero, then calls it. Rest's sleep is public:
  `slp` of 3 minus its steps, marked self-inflicted, not resampled.
- **Battle.** `turn` ≥ 1; a fresh RNG seed per world; `field` from
  bookkeeping; `request` (next).

### The request: where a world can start

`Battle::request` is what `update` resumes from. It must match the decision
the player faces now:

- **Turn start** (our request has active moves): `Phase::None`, all zero.
  Both actives alive. The common case.
- **A faint replacement** (our `forceSwitch`, or the foe's active fainted and
  we `wait`): `FaintAfterAction` or `FaintAfterResiduals`, by whether the
  faint came before the residuals (the log says which: a residual message, or
  `|upkeep|`, before the faint). `next` is 0, or `PENDING`/`LANDED` + i in the
  Spikes case (one side asked again while the other's replacement waits;
  bookkeeping sees the first replacement land). Both sides' fainted actives
  must be the ones the request names.
- **Baton Pass** (`BatonPass`): resuming needs `first`, both queued `choice`s
  and `move`s, and `quick_claw`. If the passer acted second, nothing is left
  to run (`next` = `END_OF_ACTIONS`). If it acted first, the foe's queued
  action is hidden: drawn uniformly from its legal choices in the built world
  (the user's, 2026-10-28).


## Sound: agreeing with what the player knows

- **Our side is the truth** except as listed above. That gives a strong test
  (below): build our side from our team and compare with the true side.
- **The foe's public facts stay.** Revealed species, level, gender, moves (all
  kept, even ones the set lacks), item once known, ability once shown, status,
  types, boosts, HP within its percent band, the public volatiles and side
  conditions. A world at distance > 0 changes only what the log hasn't shown.
- **HP from a percent.** `hp_percent` is a ceiling, with 99 when not full, so
  pct maps to ((pct − 1)·max/100, pct·max/100], and 100 to exactly max. Any
  HP in it is consistent; drawn uniformly (the user's, 2026-10-28). Fainted
  stays 0, alive ≥ 1. Which sides are exact is the driver's (it
  knows the view), not guessed from `stats.hp` (Shedinja's 1/1 shows as
  100/100).
- **A revealed Pokémon no set fits** (distance > 0): `match` gives it a
  leftover set of another species. The species, level and revealed facts
  stay; base stats, types and Hidden Power are its own species', and only the
  set's nature, IVs, EVs, unrevealed moves, item and ability are borrowed.
  Playable in hoenn, possibly an illegal set; sound on what's been seen.
- **Item.** The item held now: known → keep (including `None` after a
  consumption or Knock Off; `knocked_off` from bookkeeping); unknown → the
  set's. `recycle_item` from bookkeeping. The set's item can contradict the
  log only through a fact `fits` already checked (a revealed starting item),
  so at distance 0 it's consistent.
- **Ability.** Shown → keep; else the set's.
- **PP.** Our active's PP from the request is exact; bookkeeping's can be
  high into the foe's unshown Pressure, which makes a world where a move with
  0 PP is still usable. So our active's PP comes from the request (the
  user's, 2026-10-28); our bench's PP isn't in the request, and stays
  bookkeeping's. This is the one place our side reads the request rather
  than the log.
- **Sleep under Early Bird.** Decided (the user's, 2026-10-28): bookkeeping
  keeps the attempts and give-backs apart, with the same behaviour otherwise.
  Bookkeeping's count is 1 + attempts − k (k:
  Sleep Talk/Snore turns given back on switching out); with Early Bird the
  truth is 1 + 2·attempts − k'. Converting needs the attempts and k apart,
  but bookkeeping stores the merged count. Small fix: keep both. On our side
  Early Bird is known exactly; on the foe's, the built ability decides.

## Doesn't work yet

- **Volatiles bookkeeping doesn't track**, which a rollout from turn start
  needs: `choice_move` (a Choice Band lock, if the built item is one;
  derivable from the moves since switch-in), `encored_move`/`encored_slot`,
  `last_move` (Disable, Encore, Spite, Mimic, Sketch), `last_used_move`,
  `last_taken_move`/`from` (Mirror Move), `kind`/`lock`/`locked_move` (charge
  turns, Fly/Dig/Dive, recharge, Rollout's count, Bide, Rage, Destiny Bond,
  Grudge), `substitute_hp` (the foe's isn't shown; it needs bounds from the
  hits), `bide_damage`, `fury_cutter`, `move_actions` (Fake Out), and
  `Side::truant_turn`, `attract_source`. Left at 0 the world is playable, but a
  locked or charging Pokémon acts freely and Truant, Fake Out and Encore go
  wrong, on our side too. Most are public and read off the log; this is the
  "public-state template" item in CLAUDE.md. `encored_slot` and `mimicked`
  are slots, so they go through the same move-order map as the moves.
- **Consistency with the log's damage and speed.** Simple stats ignore the
  evidence (`as_attacker`, `as_defender`, move order). Fine for Ataraxos; not
  for IS-MCTS, which wants the fine model.
- **Foes outside the pool.** Every world is a pool team (or a patch of one);
  a ladder foe's real set is reachable only through the fallbacks above.
- **What the foe knows about us.** Not modelled; Ataraxos's Q over our own
  choices doesn't need it (CLAUDE.md, "Search").
## The foe's input (the user's, 2026-10-28)

Rollouts play our net for both sides, so each world also gives the net the
foe's input: what the foe's `view` and requests would have been, over the last
`window` of the foe's updates. `window` is a parameter, set by the caller to
match the net: 32 for the HistoryNet at `--window 32`. A causal net's window
(32 for cs and cs2) is per layer, and the layers stack: a decision depends on
1 + (window − 1)·`causal_depth` summaries, 63 for cs and 125 for cs2, as the
learner trains it (`run_core`) and the actor's per-layer cache matches.
Checked 2026-10-28 by perturbing one summary at a time in a window-4 net: the
newest output depends on 4, 7 and 13 summaries at `causal_depth` 1, 2 and 4.
A summary is one update (its lines and request), not a log token. Positions are absolute (`pos[t]`, t from the
game's start), so the rebuilt summaries keep the foe's real update indices.

A summary is one update's lines plus the request that ends it
(`history_net.py`'s `summarize`), so each of those updates needs:

1. **The foe's split of the log into updates**, not ours: a foe faint
   replacement is its decision while we wait, and a request with one legal
   choice is answered without the net, its lines joining the next decision.
   Who must switch is public; whether the foe had one choice, the built world
   decides (a Choice Band lock, Encore).
2. **The lines**: ours through a `View` for the foe's side (our HP to percent,
   our Pressure line dropped: exact), and the foe's HP made exact, each
   any HP in each line's percent band (the user's, 2026-10-28: any choice per
   world is fine), the latest equal to the world's. The foe's own Pressure
   line at switch-in, if the world gives it Pressure, is skipped at first
   (Claude's, not approved).
3. **A request per update**: `request_data` on a world built from the
   bookkeeping snapshot at that update and the same team. Bookkeeping is kept
   per update (a copy each; it's trivially copyable).
4. **The state tokens** from the latest bookkeeping with the sides swapped, our
   side's HP as percent, the foe's own Pokémon from its built request.

Cost: per world, `window` summaries and the history layers before its rollout.

## What works

- **Max PP is known.** Showdown gives every move 3 PP Ups (`max_pp`), so
  "max PP minus what the log shows paid" is a real number, not a guess.
- **Unrevealed moves at max PP are exact.** A move that's been used is
  revealed, and Spite, Pressure, Leppa and Grudge only touch revealed moves, so
  an unrevealed move has full PP. Only revealed moves carry error.
- **Revealed PP is close.** Exact in the omniscient stream; in a view it
  undercounts only where Pressure is hidden (the foe's split line, Skill Swap,
  Transform): 0.8% of view PP values off (`check_bookkeeping`, 20,000 games).
- **Sleep fits hoenn's machinery.** Bookkeeping's `Durations.sleep` is
  hoenn's count stepped as if no Early Bird (≤ truth; every off count in
  20,000 games was Early Bird). `randomize_hidden(battle, durations)` turns
  counts into remaining counters.
- **Public state is already there.** Field, side conditions, boosts, types,
  most volatiles, item held now, `knocked_off`, `recycle_item`, turn and
  `Result` are checked against the truth by `check_bookkeeping`.
- **Ataraxos tolerates rough worlds.** A wrong world is one sample among many
  (CLAUDE.md, "Search"); fitting stats to the observed damage isn't needed.

## Tests to build with it

- **Playable.** Every built battle passes `valid()` and plays to the end under
  random choices in a debug build (hoenn's asserts on), from every decision of
  every game in `check_bookkeeping`'s run, both views.
- **Our side is the truth.** In p's view with p's real team: the built side
  equals the true side after `mask_hidden` on both, except the listed gaps
  (PP into a hidden Pressure, Early Bird sleep, untracked volatiles), each
  counted. With the request's PP overlay, our active's PP has no exceptions.
- **The foe's side, built from its true team** in the omniscient stream:
  every field equals the truth but HP, within the percent band.
- **The foe's side from a drawn team**, in the views: revealed species, level,
  moves, status, and item and ability once known equal the truth; PP and
  sleep within `check_bookkeeping`'s bounds.
- **The foe's input.** In self-play, built from the foe's true team: the
  rebuilt updates, requests and state tokens equal the foe's real ones except
  its own exact HP and Pressure line, each counted.
- **Choices line up.** At every decision, the built battle's `choices()` for
  us equal the real request's choices, slot for slot.

## Open

1. The foe's Pressure line skipped at first (Claude's, not approved).
2. For the causal nets, the caller's window: the full 63 or 125, or fewer
   (cheaper, an approximation); measure the net's output at each on real games.

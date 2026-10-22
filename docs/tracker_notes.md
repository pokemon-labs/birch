# Tracker notes (from `feasible-spreads-doc`)

Reference notes copied from the old branch's `CLAUDE.md` (written
2026-10-19 and 10-20) during the migration, 2026-10-22, so they survive the
branch. The text below the line is verbatim but for heading levels. Where it disagrees with
`CLAUDE.md` on `main`, `CLAUDE.md` holds; the known disagreements:

- **Sides.** The old view relabelled the sides so the viewer was always P1.
  hoenn's `protocol::View` doesn't (side relabelling is the driver's).
- **The template.** Here the template `Battle` is one player's view: the
  foe's HP an estimate behind a percentage (E), revealed moves written into
  it. On `main` the template holds only the public state, HP as a percent
  on both sides, and the moves are `MoveObs` ("The model").
- **Stats and items.** IVs 0 or 31, stat item classes, tuples, the default
  order over tuples, `SpreadMasks` and `StatAux`: replaced by t sets,
  `StatKey`, `FineStats`, `SpreadSampler`, and the independent `ItemObs` /
  `AbilityObs` domains with the restriction loop ("Stats and spreads",
  "Observations and beliefs").
- **Happiness and Hidden Power.** "0 with Frustration, else 255" and
  "Hidden Power's power from the IVs" are the old rules; on `main` happiness
  is tied to Return and Frustration against Atk, and Hidden Power's power is
  70 under `Competitive` ("The set").
- **Testing** is in `CLAUDE.md` ("Testing"); the old section isn't copied.
- Names: `hit_taken`, `hit_dealt` are `as_attacker`, `as_defender`;
  `ParsedBattle` isn't on `main`; "decision 11" (PP as an interval) and
  "open choice 3" refer to the old numbering, kept below.

The old decision on PP, referred to below as decision 11: **PP is an
interval per slot** (2026-10-20, the user's): lo = hi unless a Pressure is
uncertain (after a Skill Swap we may hold the foe's Pressure silently; the
gen3 request shows only `baseAbility`, `sim/pokemon.ts:1176`). For the
foe's slots and for our Pokémon that left before a request; a move request
makes our active Pokémon's exact. Determinization samples inside the
interval.

---

### The status byte

The binary log writes the engine's raw status byte (hoenn copies libpkmn's
layout, `protocol.zig`), so it carries the sleep counter (bits 0-2) and the
Rest flag (bit 7), which Showdown's text drops ("slp"). hoenn records no
reason. The one use found is oak's (`cpp/include/libpkmn/client.h:194`): a
Rest sleep's length is public, so oak compares it exactly and normalizes
only a foe-inflicted sleep to `Sleep1`. The text still shows it
(`-status|...|slp|[from] move: Rest`, then each `cant|slp`; Early Bird
ticks twice). Our view and parser write every sleep as `slp(1)` for now.
Hidden Power's type is the same kind of loss: the move ID is typed, the
text says "Hidden Power".

### Inputs

- **P1's view**, in order, one `update` (or one request) at a time.
- **Our team**, known from the start: sets as `helpers::Pokemon`.
- **The team sizes**: `|teamsize|pN|K`, which Showdown always sends at the
  start (`sim/battle.ts:2677`). `format.hpp` drops it (libpkmn's `FILTER`).
- **`|upkeep|`** separates the actions from the faint replacements after the
  residuals (`sim/battle.ts:2821`): a faint before it is
  `FaintAfterAction`, after it `FaintAfterResiduals`. `format.hpp` drops it.
- **Our PP**: the text doesn't show it, and the foe's Pressure (never shown)
  makes each move cost 2. The request has the exact PP of the active
  Pokémon; `ParsedBattle` overwrites it at each move request.

### Identity

The text names an active Pokémon `p2a: NICK` and a benched one `p2: NICK`.
The tracker gives each new Pokémon the next party position in reveal order.
Those positions aren't the true ones, so tests match Pokémon by species.
Species Clause makes species unique, and Nickname Clause nicknames
(`data/rulesets.ts:25`). Nicknames stay in the tracker, never in `Battle`.

### What the tracker tracks

Every field of the template `Battle`, by kind:

- **P**, public: written exactly, replaying the engine's rule from the log.
- **S**, sampled: a fixed unknown with a candidate set or bounds in aux.
- **E**, estimated: a changing number the log only bounds; aux keeps an
  interval and determinization samples it.
- **C**, coupled: public given a sampled value; set after sampling.
- **D**, a hidden counter: the tracker's `Durations`, then
  `randomize_hidden`.

The foe's side is below. Our own side is the same with every aux a
singleton, except E and D.

#### `Pokemon`

| Field | Kind | Source |
|---|---|---|
| `species`, `types`, `level` | P | `switch` details |
| `personality` gender | P | `switch` details |
| `personality` nature | S | the stat aux |
| `stats` | S | the stat aux |
| `hp` | E | the last percentage, `ceil(100 * hp / max)` with 99 below max (`format.hpp` `health`), given the sampled max HP |
| `moves` ids | P revealed, S the rest | first use; also `cant` with Disable, Imprison or Taunt, `-start` Disable or Encore, `-activate` Mimic, Spite or Grudge; never a called move; the rest from the prior. Mimic and Sketch fail on a move the user knows (`data/mods/gen4/moves.ts:874`), so a successful Mimic of X rules X out of the moveset and no move is held twice |
| `moves` PP | P, or E while a Pressure is uncertain | uses counted; 3 PP Ups always; our Pressure takes 2; an interval (decision 11) |
| `status` | P | `-status`, `-curestatus`, the `switch` condition; the sleep count is D |
| `item` | S, then P | candidate set; P once shown, consumed or knocked off |
| `ability` | S, then P | candidate set (at most 2) |
| `happiness` | C | Showdown's rule: 0 with Frustration, else 255 |
| `hidden_power`, `hidden_power_type` | C, S | type from its aux; power from the sampled IVs (70 unless an IV is 0) |

#### `ActivePokemon`

- **Copied at switch-in:** `stats`, `moves`, `species`, `types`, `ability`.
  Transform, Mimic, Trace, Skill Swap and the type changes are P.
- **P, by replaying the engine's rule:** `locked_move`, `wrapped_move`,
  `disabled_move`, `encored_move`, `encored_slot`, `last_move`,
  `last_used_move`, `last_resulting_move`, `last_printed_move`,
  `last_taken_move`, `last_taken_from`, `boosts`, `toxic`, `protect_uses`,
  `stall`, `stockpile`, `perish_song_timer`, `fury_cutter`, `rollout`,
  `taunt`, `first_turn`, `recharge_timer`, `mimicked`, `truant`,
  `sleep_skipped`, `move_actions`, `renewed`, `charge_timer`, and every
  `Volatiles` flag except the D counters. Most bugs will be here; the test's
  state comparison finds them.
- **C:** `choice_move` (the first move since the switch-in, if the sampled
  item is Choice Band); `hidden_power` and `hidden_power_type`;
  `last_used_type` (when the last move was Hidden Power).
- **E:** `substitute_hp` (max HP / 4, then each hit into it estimated with
  `damage.hpp`; hidden on our side too); `bide_damage`.
- **D:** `volatiles.confusion`, `uproar`, `thrash`, `wrapped`;
  `disable_timer`, `encore_timer`.

#### `Side`, `Field` and `Battle`

- **P:** `order` (reveal order; SLOT 1 is active), `conditions` (Spikes,
  screens, Safeguard, Mist, Wish and its wisher, the future attack and its
  user), `future_sight_move`, `recycle_item`, `weather`, `weather_turns`,
  `permanent` (`[from] ability:`), `turn`.
- **E:** `future_sight_damage`, rolled at the use: the stat aux bounds the
  foe's, the roll ours.
- **`rng`**: a fresh seed at each determinization.
- **`request`**, at the decision being searched:
  - A new turn: `Request{}`.
  - A faint replacement: the phase from `|upkeep|`. `first` is P.
    `quick_claw` is sampled only if a Quick Claw holder is possible (`None`
    in OU).
  - Baton Pass: `next` and `first` are P. If the foe hasn't acted yet, its
    queued `choice` and `move` are sampled (open choice 3).

#### Other aux, not code yet

- **Items:** the item known (shown, eaten, knocked off), and a bitset of
  Plain items ruled out by non-use and behaviour. Determinization samples a
  Plain item from the prior minus those.
- **`sleep_attempts`** in place of the sleep count while Early Bird is
  possible (`Durations` steps 1 per attempt, or 2 with Early Bird), so
  `Durations` is computed after the ability is sampled.
- **`substitute_hp`, `bide_damage`, `future_sight_damage`**: intervals.

### Evidence

How aux narrows. Every rule must be sound: the truth never leaves its set.

#### Stats

- **Atk / SpA, from the foe's hits on us** (`hit_taken`): exact damage; our
  side, boosts, weather, screens and crit are known.
- **Def / SpD and max HP, from our hits on the foe** (`hit_dealt`): the
  percentages through the chain.
- **Max HP, from known fractions** (Next, 3): Leftovers, Substitute, Belly
  Drum, poison, burn, Spikes, sand, hail, Leech Seed, Curse, Nightmare, the
  heal moves, Rest; and known amounts: drain and recoil from exact damage to
  us, Seismic Toss and Night Shade, Super Fang.
- **Spe, from order:** equal-priority moves, both switching, and the
  end-of-turn per-Pokémon stages, which run faster first (`ENGINE.md`,
  "Turn frame"). A tie goes either way, so bounds are non-strict. A
  possible Quick Claw changes what order shows.
- **Every live tuple is narrowed under its own multipliers**: a Magnet tuple
  applies ×1.1 to an Electric hit; a Quick Claw tuple drops the lower Speed
  bound from "the foe moved first"; Swarm and Guts tuples read a statused
  Heracross's hit differently. The surviving tuples are the joint item and
  ability candidates ("Choice Band only with Swarm").
- **Damage is non-decreasing in each stat** (one rounding of the 4096ths
  chain, then the roll), and the evidence calls `damage.hpp` itself, never a
  port (Gen 1's Python `calc_damage` would drift).

#### Items

**What `teams/ou/` holds** (1,911 held items): Leftovers 1,576, Choice Band
175, Lum 48, Salac 46, Magnet 32, Liechi 9, Petaya 7, Black Glasses 4, Black
Belt 4, Thick Club 2, Mystic Water 2, Chesto 2, Soft Sand 1, Lucky Punch 1,
Focus Band 1.

The gen3 items by how they show (a gen3 item can be defined in
`data/mods/gen4` to `gen6`, since a mod inherits from the next gen up):

- **Silent stat multipliers**, the stat item classes:
  - Choice Band: Atk ×1.5. Off by default.
  - The type boosters: Atk or SpA ×1.1 (Sea Incense ×1.05) for moves of
    their type (`data/mods/gen3/items.ts:58`, `:204`, `:318`). Off.
  - Soul Dew (Latios, Latias; SpA and SpD ×1.5,
    `data/mods/gen6/items.ts:168`): on.
  - Thick Club (Cubone, Marowak; Atk ×2): on.
  - Light Ball (Pikachu; SpA ×2 in gen3, `data/mods/gen3/items.ts:187`): on.
  - DeepSeaTooth (Clamperl; SpA ×2): on. DeepSeaScale (SpD ×2): off.
  - Metal Powder (Ditto before it transforms; Def ×2): off.
  - Macho Brace: Spe ×0.5. Off.
- **Quick Claw**, silent: one roll per turn per holder (1 in 5,
  `sim/battle.ts:1802`); a proc moves first at speed 65535
  (`data/mods/gen3/scripts.ts:25`). Concluded when the foe moves first and
  its Speed can't allow it.
- **Silent chance items**, only ever revealed (Knock Off, Thief, Trick):
  Scope Lens (off), Lucky Punch (Chansey, off), Stick (Farfetch'd, on).
- **King's Rock** (`data/mods/gen3/items.ts:138`): assumed absent until a
  flinch comes from a move that can't flinch otherwise.
- **Announced on use:** Leftovers, Shell Bell, Focus Band, White Herb,
  Mental Herb, Berry Juice, every berry. Each one that fails to act when it
  would have is ruled out: Leftovers (below max at the end of the turn, no
  heal), a pinch berry (threshold certainly crossed, no eat), a cure berry
  (status kept), White Herb (a drop with no restore), Mental Herb
  (infatuation with no cure), Shell Bell (damage dealt, no heal).
- **Choice Band is ruled out by behaviour:** two different moves since the
  switch-in, not counting called moves or Struggle.
- **Flavor berries** reveal a nature effect when they confuse; unused.
- **Banned everywhere** (Evasion Items Clause): BrightPowder, Lax Incense.
- **Everything else** does nothing in battle.

**Stat item classes** per species and format: Plain (no stat or order
effect: Leftovers, berries, herbs, Shell Bell, King's Rock, the chance items,
no item), Choice Band, the 18 type boosters (17 types plus Sea Incense),
Macho Brace, Quick Claw if allowed, and the species' own items. At most 24
classes; with 2 abilities, 48 tuples. Pruned by reveals (an item shown keeps
its class; an ability shown keeps its tuples), by two different moves (no
Choice Band), by format bans, and by evidence (a tuple dies when a stat has
no key left, or its cheapest spread exceeds 127 points).

**Abilities that multiply the same stats**, so "impossible without Choice
Band" isn't always "Choice Band": Huge Power (Azumarill), Hustle (Togetic,
Corsola, Delibird), Guts while statused (Heracross, Hariyama), Swift Swim in
rain (Omastar, Kabutops, Ludicolo). A species with one ability has its
multiplier applied: Pure Power (Medicham), Guts (Machamp, Ursaring,
Swellow), Swift Swim (Kingdra), Chlorophyll (Vileplume, Victreebel,
Exeggutor), Marvel Scale (Milotic).

**The default order** over tuples is the user's rule: Plain first, except
the species items on by default. If no tuple survives, something is out of
the model (an unmodelled effect or a bug): mark the Pokémon "out of model"
and fall back to the full range; tests count these as bugs.

#### Abilities

- **Known:** `-ability`, `[from] ability:`, `-immune|[from] ability:`. Not
  Pressure, whose `-ability` is a split with no public line
  (`data/mods/gen3/abilities.ts:148`).
- **Ruled out:** Intimidate (a switch-in with none); Levitate (hit by a
  Ground move); Natural Cure (switched out statused, came back statused);
  Pressure (our PP falling by 1, from the request).
- Thick Fat halves the attacker's Atk or SpA for Fire and Ice moves into
  it, so it changes our hits, not the foe's stats.

#### Hidden Power type

`-supereffective`, `-resisted` and `-immune` against our known types narrow
the candidates. Damage narrows it only jointly with SpA (open choice 2).

### Determinizing

From the template, the aux and the tracker's `Durations`:

1. Fill in the unrevealed Pokémon and moves from a team or set prior, as
   safari does (out of the tracker's scope).
2. For each foe Pokémon, sample a full key and a spread (`SpreadMasks`),
   an item within the class, a Hidden Power type; compute the stats with
   `calc_stats`.
3. Sample exact HP inside the percentage (or from the chain's cell), then
   `substitute_hp`, `bide_damage`, `future_sight_damage` and the request's
   hidden parts.
4. Set the C fields, compute `Durations` (Early Bird), check `valid()`,
   reject samples that break a hard constraint, then `randomize_hidden`.

`docs/RL.md` ("Search") plans a belief net to produce these samples; the aux
is the hard constraint they must satisfy.

### How Gen 1 does it (oak and safari)

Read 2026-10-19, for reference.

- **oak's `pyoaklog.update`** runs libpkmn's `update` on the *true* battle
  with the log and Chance options, then `Log::Parser<View>` turns the bytes
  into Showdown text. The view only hides the foe's HP as
  `ceil(100 * hp / max)/100`.
- **The tracker is safari's `PSBattle`**, Python over text lines, holding a
  public `oak.Battle` and `oak.Durations`, one handler per message type. The
  same code runs on the ladder and in the test.
  - **switch:** a new species takes the next empty position in reveal
    order; updates `order`, copies to active, swaps the sleep duration,
    clears volatile durations, turns toxic into poison.
  - **move:** reveals the move on first use (not when called), takes 1 PP
    except on forced continuations, sets the last-move fields and
    `counterable`, starts Thrash, binding, Bide, Rage.
  - **-damage / -heal:** HP is `max_hp * pct / 100` rounded down;
    reconstructs `last_damage`.
  - **Substitute** HP is estimated with a Python port of the damage formula.
  - **Durations** are stepped from what's visible (`Mechanics.before_move`).
  - **Our choice** is fed in separately from `c1`.
- **Determinization is `Search.init_battles`:** copy the public battle per
  world, then write a sampled team's sets into it (revealed Pokémon matched
  by species, empty slots from the team's unrevealed sets). Teams come from
  a `TeamPredictor`.
- **Why Gen 1 needs no aux:** every DV and stat experience is maxed, and
  there are no items, abilities or natures.
- **The harness** (`tests/client.py`) runs `pyoaklog.update`, feeds
  `PSBattle`, then `compare_battles` with a **key** battle as mask and
  tolerance (Substitute HP 20, Bide 50, binding masked, the foe's HP 15,
  `last_damage` 15). Moves are compared as a subset of the true moveset.
  On a mismatch it prints the log and both battles and stops.

### Open choices (old numbering; 2 is settled on `main`: Hidden Power's damage is ignored)

1. **`teamsize` and `upkeep` in the training view**: keep them, so training
   and the ladder read the same, or have the driver pass them in.
   Recommendation: keep them.
2. **Hidden Power type from damage**, jointly with SpA. Recommendation: not
   at first; effectiveness only.
3. **The foe's queued action at a Baton Pass root:** uniform over its legal
   choices, or the policy's. Recommendation: the policy's when there is one;
   uniform in the test.

### Unverified

- The evidence rules and the item list are from memory plus spot checks of
  `showdown/data/` (the items cited above). Each rule needs its Showdown
  citation before it's written.
- That everything P can be replayed from the log alone. A field whose
  engine rule reads hidden state belongs in C or E; the state comparison
  will show which.

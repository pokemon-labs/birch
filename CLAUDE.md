# Birch: Gen III singles on Showdown, for RL, search and online play

Birch trains and plays a Gen III singles agent for Pokémon Showdown. It's
built on hoenn, the header-only Gen III engine at `~/hoenn`; hoenn's `src/`
is the include path (`#include "data.hpp"` is `~/hoenn/src/data.hpp`).
Birch's code is under `src/` (C++ headers), `python/` (Python,
the package `birch`, `pip install -e .` into `~/oak/.venv`,
`python -m birch.rl.train`), `tests/cpp/`, `tests/py/`, `tools/experiments/`,
`tools/codegen/` and `tools/box/`, and team pools under `teams/ladder/` and
`teams/selfplay/` (README's "Layout"). Any other path is hoenn's
(`view.hpp`, `format.hpp`, `damage.hpp`, `teams/ou/`, `src/data/`,
`docs/RL.md`, hoenn's own `CLAUDE.md`).

`main` restarted on 2026-10-20; from the earlier work, `docs/tracker_notes.md`
has the reference notes and `docs/feasible_spreads/` the feasible spreads doc.

Each header's top comment and each checker's header say what it does and
what it skips; this file holds only decisions and pointers. Everything
here is the user's decision unless marked **draft** (not approved) or
**Claude's** (proposed, accepted). The long design log is this file's git
history (before 2026-10-30).

## Working with the user

**Be cautious, and don't push ahead.** While a design choice is still open,
don't offer to write, add or commit the thing it affects. Lay out the open
choices and their tradeoffs, give a recommendation, and wait for the user to
decide. Point out assumptions and unverified claims rather than smoothing
over them. (Following Showdown is not an open choice.)

## The goal

Policy-gradient self-play on hoenn, then play on the ladder with test-time
search: a **belief net** samples **determinizations** (hoenn `Battle` +
`Durations`) consistent with what the player has seen, and **rollouts** in
them pick the move.

Hoenn assumes perfect information. A Showdown player gets only:

- **the log**: their split view (`protocol::View`, `view.hpp`): the foe's
  HP as a percent, hidden counters gone, the foe's Pressure gone;
- **the request**: Showdown's `|request|` JSON (legal choices, own side's
  snapshot).

Training turns each true battle into exactly that, `view(p)` plus a request
built from the true battle; on the ladder, `TextParser` and the JSON give
the same. The agent never sees anything else. The encoder's tokens and the
action mask come straight from the log and request, with no model.

## Models

A **model** maps one player's private information (their split log and
requests) into its parameters. It:

1. tracks the public state: a template `Battle` + `Durations`, HP as a
   percent on both sides;
2. infers the foe's hidden sets;
3. gives engineered features and auxiliary-target masks;
4. gives the belief net its decoding masks (a field's domain given the
   fields already sampled);
5. builds determinizations that pass `valid()`;
6. backs the Showdown client.

Two kinds:

- **2-player** (self-play RL, no search): features only. M(p1) × M(p2),
  never a joint map (that colludes), computing the public part once.
  Reads hoenn directly; its P2 half is what the foe knows about us.
- **1-player** (test time): features, masks, determinizations, client.
  Coarse or fine, differing only in the stat model:
  `InfoPokemon<CoarseStats>` / `<FineStats>`.

Every model is **sound**: under `Assumptions::None` the truth never leaves
its sets. Coarse ⊇ fine.

### Obs

Each log message and the request become **Obs**: `struct Obs {
protocol::ArgType type; uint8_t data[11]; }`, the Writer's bytes
zero-padded (`src/obs.hpp`, `split`). Models update with
`model.update(latest, span of previous updates)`, so rules can see absence
(no Leftovers heal) and apply evidence retroactively. Absence is the
model's to detect, not an Obs. No Viewer: views differ only in the foe's HP
and Pressure, so rules read every view alike.

Showdown sends each log chunk, then each side's request; tie a request to
the chunk before it. Not strictly alternating: mid-turn faints, `wait`
requests, `|error|` + `update: true` with no log, a final log with no
request, two switch requests in a row when a replacement faints to Spikes.

### Observations and beliefs

- **Observation fields never depend on beliefs**; beliefs (stat sets) are
  updated from them, never the reverse.
- A field is an array over a hoenn enum, never redefined. `ItemObs`,
  `AbilityObs` are bool domains (evidence only clears; a singleton is
  "must be"). `MoveObs` is per move: 0 can't, 1 might, 2 has, 3
  contradiction.
- Item, ability and nature are independent domains. The **restriction
  loop** is their only link to the stat model: clear a value no spread
  under it fits, repeat to a fixpoint. Joint constraints are the model's,
  asked by the decoder; the determinizer rejects what still fails.
- **Assumptions**: `None` (format rules only, never infeasible);
  `Competitive` adds player assumptions (species items, useless
  items/abilities dropped, Hidden Power 70). When the truth breaks it,
  rebuild from stored observations under `None` (when/how: later).
- Evidence is stored independent of unknowns (sleep attempts, not a wake
  turn) so it applies retroactively.

### Sets and stats

- A set: public on switch-in (species, level, shiny, gender, nickname);
  hidden (moves, item, ability, nature, EVs, IVs); minor (Hidden Power,
  happiness). Only the stored moveset is modelled; Mimic, Sketch and
  Transform later.
- Every IV 0-31. A stat depends on t = IV + EV points (0-94); at level 100
  `nature(2·base + t + 5)`.
- **Stat keys** `StatKey {stat, effect, ability, item}`, only what acts on
  that stat (`model/stats_fine.hpp`, checked by `check_stat_keys`). Every
  key exists from battle start.
- **FineStats**: exact t sets per key, exact counting and sampling.
  Evidence via `as_attacker` / `as_defender` in a scratch `Battle`.
- **CoarseStats** (`model/stats_coarse.hpp`): per-key value intervals
  (Atk, SpA, Spe; HP × Def, HP × SpD), by bisection on `dmg()`
  (`model/damage_args.hpp`). Fed by `CoarseTracker`
  (`model/coarse_tracker.hpp`, **draft**), hits from `model/log_hits.hpp`,
  Speed orders from `model/log_order.hpp`, max HP bounds from Substitute's
  cost, fixed damage and Endeavor (`model/log_hp.hpp`; bounds only, each
  change alone from its percents). Skipped cases are listed in
  those headers (sound, looser; fine for now). Quick Claw ignored,
  Transform skipped.
- Hidden Power's damage is ignored; its type and power are their own
  domain.
- **A prior never narrows the sets.** `model/spread_sampler.hpp` samples
  spreads by `IvPrior` × `BudgetWeight`.
- Combination legality: `model/validator.hpp` (Showdown's gen 3 OU
  validator). Whether it runs in the restriction loop is open.

## Training

The GPU is the bound, so only the env is C++.

- **Env** (`src/env.hpp`, `python/_ext/env.cpp`): lockstep self-play,
  fixed shards with their own RNGs. One-choice requests are answered in C++
  and their tokens join the next decision. A hidden-illegal pick gets
  Showdown's error and an `update` re-request.
- **Teams**: pooled team files (none = random teams). Exp3 over the pool
  (`python/rl/teams.py`), γ annealed, η = γ/K; `--team_eta 0` on the big
  corpus (`teams/selfplay/adv_ou_teams_showdown.txt`). Pair records in `Pairs`.
- `max_turns` 300, a capped game a draw (`--at_cap draw|drop|bootstrap`).
- **Net**: `cs` (default, `python/nn/causal.py`, shared encoders in `encoders.py`,
  4.68M): line and update encoders, causal layers over a 32-window of
  summaries, a decision block over value, history, request and bookkeeping
  state tokens (`src/state_tokens.hpp`). `cs2` is deeper; `cs_tiny` for
  tests. The HistoryNet and matchup net are removed.
- **Heads**: policy keys per choice from the Choice byte + the target's
  request token; value is W/D/L by cross-entropy against TD(λ).
- **Loop** (`python/rl/train.py`, `buffer.py`): stratego's losses (clipped
  PPO, KL to data policy and magnet, λ 0.8 / 0.5). Minibatches are whole
  trajectories; `--microbatch` accumulates. Defaults are in the code.
- **Eval**: `python/eval/agents.py` anchors that see only what a player
  sees (`MaxDamage`, `NetAgent`); read `eval_net/`, not the lagging EMA.
  Head-to-head by hand: `python -m birch.eval.h2h`.
- Runs go to the HF repo `opencover/birch-runs` (`tools/box/hf_sync.sh`); get
  results with `hf download`. The ladder bot is "birch's brew".

## Search

- **Ataraxos** (planned): many sampled worlds, a short rollout per
  (choice, world), Q = mean leaf value. Tolerates coarse worlds.
- Keep model, determinizer and search separate.
- **ADV 1v1** (`docs/OVO.md`, parallel to singles): perfect-info 1v1
  self-play on hoenn's `ovo`, then Bayesian game solving on IS-MCTS.

## Testing

- **Public-state comparison**: each step, the model's template against the
  truth, masked to public fields; durations exact. Early Bird banned for
  now.
- **Determinization replay** (**draft**): replay from turn 0 in a sampled
  world with forced choices and RNG; `view(p)` must match. Open: starting
  sets, what counts as failure.
- **Divergence test** (**draft** details): worlds differing in one field;
  the first turn no try matches is a divergence the model must rule out.
  `tools/experiments/check_divergence.cpp`.
- Checkers in `tests/cpp/` must stay at 0 failures. CI
  (`.github/workflows/test.yml`) runs them against hoenn's latest main,
  plus `tests/py` on CPU. Torch is in `~/oak/.venv` locally.

## Status

Built and checked: `model/` (fine and coarse stats, damage args, spread
sampler, validator, observation fields, learnsets), `src/obs.hpp`,
`src/bookkeeping.hpp` (**draft**; also PP and sleep counts as bounds),
`src/determinizer.hpp` (**draft**: nearest pool team to the seen sets),
`text_parser.hpp`, `client.hpp`, training.

Next for the model: skipped moves Bookkeeping can give; `as_defender` into
`rollout_spreads` and `ban_resolution`; the full tracker with public state;
known-fraction HP changes into `as_defender`'s chain.

Next for training: the learner is bound by CPU kernel issue (bigger
microbatches or learner CUDA graphs).

## Open choices

1. Do requests update the 1-player model? (The Obs design says yes;
   confirm.)
2. Does the 2-player model replace the coarse model for training features?
3. Multi-hit moves as per-hit evidence or dropped; Beat Up's hits stored;
   Hidden Power's power dropped from the field; `ItemObs` as the
   *starting* item with Knock Off as public state (Claude's
   recommendation); `long double` vs `double` in the spread sampler.
4. A prior from `teams/ou` spreads; a joint item × nature line in
   `rollout_spreads`; no Choice Band or type item under `Competitive`.
5. Movesets, one question at a time: the count and stored facts; "at least
   one" facts (Imprison success, Conversion, Assist) as clauses or dropped;
   Mimic/Sketch/Transform; legality in the restriction loop or the
   determinizer; event conditions feeding other domains; gender and shiny
   as fields; Struggle's slot-PP tie; Assist across the party.
6. The name `Obs` (clashes with `ItemObs` etc.); whether the 2-player model
   reads Obs; the request's Obs.

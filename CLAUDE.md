# Birch: Gen III singles on Showdown, for RL, search and online play

Birch is a suite of tools for Gen III singles on Pokémon Showdown, mainly
for reinforcement learning, search and online battling. It's built on
hoenn, the header-only Gen III engine at `~/hoenn`. Hoenn's `src/` is the
include path, so `#include "data.hpp"` means `~/hoenn/src/data.hpp`.
Unless a path is under `src/` here, assume it's hoenn's: `docs/RL.md`,
`view.hpp`, `format.hpp`, `damage.hpp`, `teams/ou/`,
`src/data/`, and hoenn's own `CLAUDE.md`.

`main` restarted the code on 2026-10-20; the earlier work is the local
archive branch `feasible-spreads-doc` ("Archive").

## Working with the user

**Be cautious, and don't push ahead.** While a design choice is still open,
don't offer to write, add or commit the thing it affects. Lay out the open
choices and their tradeoffs, give a recommendation, and wait for the user to
decide. Point out assumptions and unverified claims rather than smoothing
over them. (Following Showdown is not an open choice.)

## The goal

Train a Gen III singles agent for Pokémon Showdown with policy
gradient (actor-critic, PPO-style, regularized as **Ataraxos**:
`docs/RL.md`, "Training") on hoenn self-play, then play it with
test-time search: a **belief net** samples **determinizations** (hoenn
`Battle` + `Durations`) consistent with what the player has seen, and
**rollouts** in those worlds pick the move.

Hoenn is mechanics only and assumes perfect information everywhere. A
Showdown player gets two things per decision:

- **the log**: their **split** view of the battle log (the foe's HP as a
  percentage, hidden counters gone, the foe's Pressure gone);
- **the request**: Showdown's `|request|` JSON. It holds the legal choices
  (active moves with PP and disabled flags, `trapped`, `forceSwitch`,
  `wait`) and a snapshot of the player's own side (each Pokémon's
  condition, stats, moves, item, `baseAbility`).

So the training loop runs batches of **true battles**, as a Showdown server
does, and turns each into exactly what Showdown would send each player:
the log through `view(p)` (hoenn's `protocol::View`, `view.hpp`), and a request built from
the true battle and its legal choices. The agent only ever sees those two,
in training and on the ladder (the user's, 2026-10-20).

```
 true battle (hoenn, training)          Showdown server (ladder)
        │ update, choices                       │ text stream, |request|
        ↓                                       ↓
   log bytes ── view(p) ──┐          text ── TextParser ──┐
   RequestData(true) ─────┤                               ├─ RequestData(JSON)
                          ↓                               ↓
                   observation: (log_t, request_t), one per decision
                          │
          ┌───────────────┼──────────────────────────┐
          ↓               ↓                          ↓
     encoder input   action mask                   model
     (tokens; no     (request only;                  │
     modelling)      no modelling)                   │
          │               │            ┌─────────────┼──────────────┐
          ↓               ↓            ↓             ↓              ↓
       policy / value / belief nets ← engineered   belief-net     determinize:
                                       features    decoding masks  hoenn Battle
                                                                   + Durations
                                                        │
                                                        ↓
                                              search: Ataraxos rollouts
                                              (later, maybe IS-MCTS)
```

## The model

### What a model does

1. **Tracks the public state**: a template hoenn `Battle` + `Durations`
   with `sides[]` (screens, weather, side and field conditions, durations,
   HP as a percent), shared by every determinization. Bench information is
   private; nearly everything else is public, with a few exceptions still
   to be listed (the user's, 2026-10-22).
2. **Infers the hidden sets**: observation fields (item, ability, moves,
   ...) and beliefs derived from them (the stat sets).
3. **Gives the networks engineered features** (stat bands, item and
   ability candidates, HP bounds), and masks for auxiliary targets (no
   need to predict what's already known). The labels themselves come from
   the true battle.
4. **Gives the belief net its decoding masks**: a field's domain given the
   fields already sampled.
5. **Builds determinizations**: with a belief sample, a hoenn `Battle` +
   `Durations` that passes `valid()`.
6. **Backs a Showdown client** (1-player models only).

Not from a model (the user's, 2026-10-20): the encoder input (tokens per
message, per own Pokémon, per choice) and the policy's action mask come
straight from the log and the request. A model is needed to sample: a
random team is nonsense, and rejection sampling random teams against the
history never accepts.

### Signals and the two kinds of model (the user's, 2026-10-22)

The game is a partially observable stochastic game with simultaneous
moves. Each step gives one public signal and two private ones (one per
player). A history is the sequence of signals so far. **Public
information** is the public history; player p's **private information** is
p's private history plus the public history. Here the public signal is the
spectator's log; p's private signal is what p's split log and request add
to it.

A **model** is a map M from one player's private information into the
model's parameter space. There are two kinds:

- **2-player models**: for self-play RL only. Self-play doesn't search
  (Ataraxos didn't need it, and it's expensive; worth reconsidering
  later), so they give no belief-net masks, only engineered features:
  smooth stat bounds, a single enum + Unknown per field rather than
  domains, if even that. A 2-player model is M(private p1) ×
  M(private p2), never a joint N(private p1, private p2): a joint map
  colludes, which RL mustn't do. It's also not `Model[2]`, which would
  compute the public part twice: one object does the public part once and
  both private parts. Its update takes the omniscient log (which gives
  both split logs and the spectator log) and needs no request, since it
  reads hoenn directly: the true battle, durations, choices and result.
  Its P2 half gives **what the foe knows about us**.
- **1-player models**: for test-time games. They give engineered
  features, belief-net masks and determinizations, and back the client.
  Their update takes one player's split log and request.

The public state comes out the same whichever log builds it. The template
holds HP as a percent on both sides; a 1-player model knows p and masks
p's split log down to public itself (exact HP to percent on p's own lines;
p's own Pressure line dropped). So the models need no spectator view.
(hoenn has one anyway since e082617: `protocol::Spectator`, Showdown's
channel 0, P2's view of P1's view. Available for tests or the 2-player
model's public part; nothing uses it yet.)

### 1-player models: coarse and fine (the user's, 2026-10-20 and 10-21)

They differ only in the stat model; the observation fields, the evidence
rules and the restriction loop are shared. One type templated on it:
`InfoPokemon<CoarseStats>` / `<FineStats>`, the `Info` prefix because
"observation" means the agent's raw (log, request) input.

- **Coarse**: stats as intervals over stat values. For engineered
  features and Ataraxos rollouts.
- **Fine**: stats as the exact feasible sets over t ("Stats and
  spreads"), with exact counting and weighted sampling of spreads. For
  sharp determinizations, IS-MCTS especially.

Each stat model answers the same questions for the fields it's restricted
to: which values still fit, and a spread sampled from what's left.

Every model is **sound**: the truth never leaves its sets under
`Assumptions::None`. The coarse model's sets contain the fine model's.

**Containment** (A's possibilities inside B's; the user's ask,
2026-10-21; draft, not approved): elementwise for the observation arrays.
For fine stats, per key: project A (clear every t bit and grid cell no
feasible vector uses), then compare bitwise; tested by exact counting
(A ⊆ B iff |A ∩ B| = |A|) and by enumeration on shrunk instances. Coarse:
per-stat interval containment, sufficient but exact only when both are
tight under the budget.

### Obs: from the log to the model (the user's, 2026-10-22)

- **The log no longer updates the models directly.** Each newline-separated
  message (of `view(p)`'s bytes, or Showdown text parsed into them), and
  the request, produce a sequence of **Obs**. An Obs is one raw message
  (the user's, 2026-10-23): `struct Obs { protocol::ArgType type; uint8_t
  data[11]; }`, the Writer's bytes zero-padded to the longest message
  (Switch, Drag), so a rule can look back through the history, which the
  variable-size bytes can't be walked in. An update is a
  `std::vector<Obs>` (`split`, `src/obs.hpp`), a log a sequence of them.
- Models update by `model.update(latest update, span of previous updates)`. The
  span is what lets a rule see what didn't happen (no Leftovers heal) and
  apply evidence retroactively.
- Obs is the layer between the history (log + request) and the model: one
  extraction serves training and the ladder, and every model reads the same
  stream.
- **Absence is the model's, not an Obs** (the user's, 2026-10-22): the log
  has no message for a missing Leftovers heal, so the fine model detects
  absence from the Obs sequence.
- The request produces Obs too (the user's, 2026-10-22).
- **Request and log order** (read from `~/pokemon-showdown/sim/battle.ts`,
  `sendUpdates`; whether the live ladder matches is unchecked): each log
  chunk is sent, then each side's request. Not strictly alternating: a
  faint ends a chunk mid-turn with a switch request; the side with nothing
  to do gets a `wait: true` request; an invalid or unavailable choice
  gives `|error|` and an `update: true` request with no new log (probably
  how `maybeTrapped` resolves, unchecked); the end has a log and no
  request; a reconnect resends the request. So tie each request to the
  chunk before it. Since hoenn's port of Showdown c0845f3 (2026-10-24), a
  replacement that faints to Spikes is asked again while the other side's
  replacement waits (gen 3 `checkFainted` after each switch; hoenn's
  `Request::next`), so one faint phase can give two switch requests in a
  row. `test_env` passes with it. The same port moved some log lines:
  Destiny Bond and Grudge print before the faint line, Pursuit's faints
  before the switch, and a future attack's faint waits for the residuals'
  end.
- **No Viewer** (the user's, 2026-10-23; replaces 2026-10-22's typed
  categories per `Viewer`). Showdown's channels differ only in the other
  side's HP (hp/max becomes percent/100) and its Pressure line being
  dropped, so the rules read every view the same way and a model takes the
  HP the message shows (`Bookkeeping` writes it into `hp` and `stats.hp`).
  Which view it was is the driver's.
- Open: the name (`Obs` clashes with `ItemObs`, `AbilityObs`, `MoveObs`,
  which are model state); whether the 2-player model reads Obs too; the
  request's Obs.

### Observations and beliefs (the user's, 2026-10-20 and 10-21)

- **Observations are kept apart from beliefs.** The observation fields
  never depend on a belief; beliefs (the stat sets) are updated from them,
  never the other way, so every later belief stays compatible with every
  earlier state. This is correctness, not a trade-off.
- **An observation field is an array over a hoenn enum**, indexed by
  casting the value; hoenn's enums are never redefined. `ItemObs` and
  `AbilityObs` are **domains**: `bool`, true "can be", false "can't be";
  "must be" is a **singleton**; evidence only clears values. `MoveObs` is
  ternary (below). Constructors take the species, the format and the
  `Assumptions`, with the bans hardcoded.
- **Item, ability and nature are independent domains.** Log observations
  clear them directly (Leftovers announced, Flash Fire activates). The
  stat model, **restricted** to the current domains, clears a value when no
  spread under it fits the stat evidence (Choice Band, Adamant); repeat
  until nothing changes. That loop is the only link between the domains
  and the stat model.
- **Joint constraints are the model's, not the domains'** ("Choice Band
  only with Swarm"). The belief decoder asks the model for the next
  field's domain given the fields already sampled; determinization rejects
  what still fails.
- **Assumptions**: `None` assumes only the format's rules and must never
  be infeasible. `Competitive` adds what players assume (species items
  only on their species; the useless items and abilities in `item_obs.hpp`
  and `ability_obs.hpp`). If the truth breaks it (a ladder foe's Aguav
  Berry), the model is rebuilt from the stored observations under `None`;
  when and how is later.
- **Evidence is retroactive** (smoothing, not just filtering). Store it in
  a form that doesn't depend on the unknown (sleep attempts, not a
  wake-up turn) and compute the dependent value once the unknown is fixed
  or sampled.

### The set (the user's, 2026-10-21)

A **set** is everything private about one Pokémon:

1. **Public on switch-in**: species, level, shiny, gender, nickname.
2. **Hidden and salient**: the moves, then item, ability, nature, EVs and
   IVs, tied together by damage and percent observations.
3. **Minor**: Hidden Power's type and power, happiness.

- **Active movesets are deferred**: only the stored moveset is modelled;
  Mimic, Sketch and Transform make the active one a mixture over it, later.
- **Under `Competitive`, Hidden Power's power is 70**, so with Hidden
  Power in the set every IV is 2 or 3 mod 4 (0 Atk is out).

The unseen moves are independent of the other hidden fields except
through: Struggle under a possible Choice Band lock (the only one from the
log alone); event moves (fix ability, nature, IVs, cap EVs); Hidden
Power's type (IV low bits); Return and Frustration (happiness against
Atk). Soft evidence (Sleep Talk's pick, the foe's choices) is the belief
net's.

### Stats and spreads (the user's, 2026-10-21)

- **Every IV 0-31.** A stat depends on IV and EV points only through
  **t = IV + points** (0-94); at level 100 it's `nature(2·base + t + 5)`.
  The fine model keeps the set of t per stat; t costs at least
  `max(0, t − 31)` points, at most 63 per stat and 127 in all.
- **Stat keys**: a t set is keyed per stat by `StatKey {stat, effect,
  ability, item}`, only the ability and item that act on that stat, the
  rest folded to `None`. The lists are in `model/stats_fine.hpp`, checked
  against hoenn's `damage()` and Speed by `tools/check_stat_keys.cpp`.
- **`FineStats` holds every key from battle start** (species, format,
  `None`), so evidence rules narrow every key and take no domains. A
  missing key means every t; an empty set means ruled out.
- **Evidence rules compute hits** in a scratch hoenn `Battle` the tracker
  gives them, each key's stat, ability and item written in:
  `as_attacker` (the foe's hit on us) and `as_defender` (ours on the foe,
  HP × Def or SpD grids). The pinch abilities need the foe's exact HP.
- **Pruning by nature**: a stat is monotone in its nature effect at fixed
  t, so test the boundary nature first; for one observation reading two
  stats (confusion's self-hit), the boundary is + on one, − on the other.
- **Hidden Power**: its damage is ignored for now; its type (from
  effectiveness messages) and power are their own domain, not coupled to
  the t sets. The slack is accepted; the determinizer picks IVs fitting
  both and rejects the rare failure.
- **A prior never narrows the model's sets.** `model/spread_sampler.hpp`
  draws IVs and EVs in proportion to an `IvPrior` (a mixture of per-stat
  IV tables) times a `BudgetWeight` (default `soft(λ)`, preferring 127
  points spent), uniform over spreads under it, with the same DP as
  `FineStats::count`.

### Movesets (2026-10-21; only `MoveObs` approved)

- **`MoveObs`** (the user's): one `Knows` per `Move`: 0 can't have, 1
  might have, 2 has, 3 contradiction. Updates go by value: seeing a move
  makes "might" "has" and "can't" a contradiction; ruling one out the
  reverse. So seen L ⊆ moveset ⊆ possible U; the count (1-4) isn't in the
  field. The constructor rules out what the species can't learn
  (`model/learnsets.hpp`, from Showdown's validator) and what the format
  bans; combinations are left to the sampler.
- **Evidence per move**: a move used; the foe's Imprison fails (no shared
  move); our move stopped by Imprison (they know it); the foe's Mimic or
  Sketch on our move fails with no public cause (they know it); Struggle
  with no lock possible (every unseen move blocked by Taunt or our
  Imprison; under Torment alone, no unseen moves).
- **Evidence that isn't per move**: the foe's Imprison succeeds, Conversion's
  type, Assist (some teammate's move), Struggle on a seen move (ties the
  move to its slot's PP).
- **Legality of combinations**: `model/validator.hpp` ports Showdown's
  `validateSet` and `validateTeam` for gen 3 singles, OU only for now
  (the user's), checked against Node by `tools/check_validator.cpp`. The
  user's idea, not decided: run it as an implicit observation whenever a
  set's fields change. Claude's sketch, unchecked: free moves plus moves
  from one live source (an event or an egg chain); U is the free moves
  plus the live sources'; a seen non-universal move narrows the ability,
  nature, IVs and EVs to the live sources'.

Questions for the user, one at a time:

1. The count, and whether facts are stored beside `MoveObs`.
2. "At least one" facts (Imprison success, Conversion, Assist): keep them
   as clauses, or drop them (sound, looser)?
3. Original and current movesets for Mimic, Sketch and Transform.
4. Combination legality in the restriction loop, or left to the
   determinizer? First measure the one-source idea on the OU species.
5. Do event conditions feed the other domains and the stat model?
6. Gender and shiny as observation fields (they're public).
7. Struggle's tie between a seen move and its slot's PP.
8. Assist across the party, unrevealed teammates included.

## Training (2026-10-23, updated 10-26)

The env outruns the 4090's actor (HistoryNet: 2.48M decisions/s against
26k, ~95×; cs: 0.58M with state tokens on 8 threads against 130k, ~4.5×;
"Measured" below), so the GPU is the bound and everything but the env is
Python (the user's).

- **Env** (`src/env.hpp`, bound by `nn/birch_env.cpp`, plain pybind11 +
  numpy): lockstep self-play, `step(picks)` answers every pending decision
  and returns the next ones (flat tokens + offsets, requests, hoenn Choice
  bytes + count, the games that ended). Fixed shards with their own RNGs,
  so the output doesn't depend on the thread count. A request with one
  choice is answered in C++ and never reaches the net; its tokens join the
  player's next decision (the user's).
- **Input**: each player's `view(p)` (hoenn's `protocol::View`), not the
  omniscient log, plus the request. A hidden-illegal pick gets Showdown's
  error and a re-request with `RequestData::update` set, its own token
  (the user's); the rejected pick stays in the trajectory as an action.
- **Teams**: team files as every hoenn tool takes them, pooled (the
  user's); none means truly random teams. **Exp3 over the pool**
  (`nn/teams.py`, the user's, 2026-10-23) replaces Ataraxos's setup net:
  both sides draw from one p = (1 − γ) softmax(log w) + γ/K; a game is two
  rounds, P1's team rewarded s = (result + 1)/2, P2's 1 − s, each over the
  probability it was drawn with (the env reports it). The weights persist
  over the run; the draw counts (`team_counts`) are the Nash estimate.
  γ 0.1, η = γ/K by default (Claude's). γ anneals over Exp3 rounds (the
  user's, 2026-10-25: a fixed γ costs about (e − 1)γ of regret forever):
  γ_t = max(0.01, 0.1 (1 + t/3M)^−0.5), about 0.04 at 16M rounds, η_t =
  γ_t/K coupled, no warm-up; `q_avg`, the softmax averaged over rounds, is
  a second Nash estimate without the exploration floor. On the 4,863-team
  corpus, `--team_eta 0` (= γ/K ≈ 2e-5); 1e-4 is past Exp3's stability
  bound at that K and collapsed a 50-team pool to p_eff ≈ 2 in 7
  iterations. **Pair records** (`nn/teams.py`'s `Pairs`, 2026-10-26): W/D/L
  and capped per ordered team pair, saved in `teams{it}.npz` and in
  checkpoints; `nn/pairs.py` prints them.
- **`max_turns`** 300, a capped game a draw (the user's, 2026-10-26;
  dropped at 200 from 10-25, a tie at 100 before). `--at_cap`: `draw`
  (default) is the env's tie, in the trajectories, Exp3 and the matchup
  net; `drop` keeps no trajectory, Exp3 round or matchup example;
  `bootstrap` keeps the trajectories, each ending on its last decision's
  own value (`buffer.py`'s `truncated`), with no Exp3 round or matchup
  example. Random play on the OU teams: 74 decisions a side (p50 65, p99
  184), 6.2% capped at 200 against 22.9% at 100. D's games: 0.09% capped,
  0.58% ties.
- **Policy head** (`nn/policy.py`): q from the active Pokémon's request
  token; k per choice = key(E[Choice byte] + the target's request token:
  move slot i, side slot s, nothing for Struggle). The user's idea of
  learned "move 3" / "switch 2" tokens; the content added so the label
  isn't blind.
- **Value head**: the HistoryNet has one logit, P(win) with a tie worth
  1/2, by BCE against TD(0.8) returns (the user's, 2026-10-23: ties are
  rare, so not the paper's categorical). The causal net has W/D/L logits
  by cross-entropy against TD(λ) over the distribution (the user's,
  2026-10-26: draws happen in stall against stall; `buffer.py`'s
  `returns_and_advantages_wdl`). Advantages are GAE(0.5) over the expected
  outcome in [−1, 1], the paper's, so the 0.01 filter and the loss weights
  keep their scale (Claude's).
- **Nets** (`--size`):
  - `default`, the **HistoryNet** (`nn/history_net.py`, 21.2M): run D.
  - `cs`, the **small causal net** (`nn/causal_net.py` +
    `causal_actor.py`, 4.68M; the user's ask, 2026-10-26: under 5M, the
    same input, a causal history encoder). The HistoryNet's line and
    update encoders, then 2 causal layers over a player's summaries in a
    sliding window of 32, then a decision block over [value, history, the
    11 request tokens, 9 **bookkeeping state tokens**]. The state tokens
    (`src/state_tokens.hpp`, `SelfPlay(..., state)`, `obs["state"]`;
    approved as additive input, 2026-10-26) flatten what the player's
    `Bookkeeping` holds: the field, both actives, the foe's 6 by slot.
    The actor keeps each layer's keys and values per (battle, player), so
    a decision costs one position; with `--graphs` (CUDA, default on) the
    step runs at fixed shapes as CUDA graphs. Chosen over a GRU (R) and a
    shrunk HistoryNet (S1) by the box bench (2026-10-26, "Status"); the
    user settled on it. `nn/test_causal.py` checks it.
  - `tiny`, `cs_tiny`: for tests.
- **History length** (2026-10-26): the actor and learner group decisions
  by history length (`--hist_edges` 16,48,128, each group padded to its
  own longest; `policy.buckets`); `--window` caps the summaries a
  HistoryNet decision sees (0: all). D runs window 32 from iteration 1550
  (the user's: ckpt1500 at window 32 scored 0.480 [0.459, 0.502] against
  itself at full history, with 29% of decisions past 32).
- **Loop** (`nn/train.py`, `actor.py`, `buffer.py`): stratego's `rl.py`
  losses and defaults (clipped PPO, KL to the data policy, annealed KL to
  the magnet, categorical value, λ 0.8 / 0.5, the advantage filter, one
  epoch, EMA). An iteration plays until K games end; games in progress
  carry over (Claude's recommendation, accepted). A minibatch is whole
  trajectories, since a decision's input is its player's game so far; the
  actor keeps a summary cache per (battle, player). `--microbatch` splits
  a minibatch into passes of whole trajectories and accumulates their
  gradients, weighted by kept decisions, for one optimizer step (the
  user's go-ahead, 2026-10-24; `test_train` checks it against one pass). Magnet: half moves,
  half switches, uniform within, by default; `uniform` as an option
  (Claude's recommendation, accepted).
- **Defaults** (the user's, 2026-10-25, now the code's): `games_per_iter`
  16384 and `minibatch` 6144, `--microbatch` for memory. The paper took
  ~6k kept decisions a step (`docs/SURVEY.md`, item 1). EMA 0.99 per
  iteration (stratego 0.999 over 42k iterations), for the move net and
  the matchup net. Left to Claude: the schedules step once per
  `schedule_decisions` 5e6 trained decisions (stratego's code counts
  iterations), `temperature_floor` 0.005 (stratego 0.001), `save_every`
  15, `eval_every` 7. The box runs override them: D and cs1 use
  `games_per_iter` 2048 and `lr_ceil` 3e-4 ("Status").
- **Learner speed** (2026-10-26): `--compile` compiles the net's forward
  and `summarize` (`nn/test_compile.py` checks it against eager). The
  learner keeps an iteration's data on the GPU, pads lines there and
  reads its stats back once (`train_prep_s`, `train_issue_s`,
  `train_wait_s` in `log.jsonl`): 8.1 → 4.2–6.0 s an iteration for cs. It
  is still bound by the CPU issuing kernels.
- **Matchup net** (the user's, 2026-10-25; `nn/matchup.py`, in
  `train.py` as `--matchup`, on by default with a pool): for team
  building later. Exp3 stays; the matchup net trains on the same games and
  feeds nothing back yet. Input: a whole pool team (species, moves, item,
  ability, nature, EVs, IVs; slot 0 marked as the lead). Output P(A beats
  B) = σ(M(A, B)), a tie 1/2, by BCE on s = (result + 1)/2.
  - Form: M(A, B) = g(A, B) − g(B, A), antisymmetric by construction.
    Per-team self-attention over the 6 sets, then cross-attention between
    the two teams (the user's first idea, x(A)·y(B) − x(B)·y(A), was
    replaced by attention, Claude's recommendation, accepted).
  - Size: d 384, FF 1536, 6 self + 4 cross layers, 19.3M (the user's).
    A cross layer attends to both teams' tokens with an own / foe
    embedding on the keys, so one pass gives g(A, B) and g(B, A)
    (Claude's).
  - Data as Ataraxos's setup net (paper S3.3): the games that finished in
    the iteration, no window (the user's); 5 epochs, batch 1024, Adam
    LR 5e-5, grad norm clip 0.5, its own EMA; from iteration 0.
  - Pool only, no truly random teams (the user's); the env exposes the
    pool's sets as `team_sets` (`src/env.hpp`'s `encode_set`: Hidden Power
    typed, stats computed). Auxiliary targets (margin, per-Pokémon
    outcomes) paused (the user's); win/loss alone is the baseline.
  - Evaluate on held-out pairs and held-out teams (Claude's, not
    approved), against the empirical per-pair rate and a skew form over
    team-ID embeddings. Logged now: each iteration's loss and Brier on its
    games before training on them (`matchup/before_*`, net and EMA), a
    held-out score over mostly seen pairs.
- **Evaluation**: anchors that read only what a Showdown player reads
  (the user's, 2026-10-25): `nn/agents.py`'s `RandomAgent`, `MaxDamage`
  (expected damage against the foe's active, from the request and the
  log) and `NetAgent` (a checkpoint), each acting on the env's tokens,
  request and choices. Defaults `random,maxdamage`; both the EMA
  (`eval/`) and the current weights (`eval_net/`) are evaluated; read
  `eval_net/`, since the EMA lags ~100 iterations. Checkpoint against
  checkpoint by hand with `nn/h2h.py A.pt B.pt TEAMS [--weights ema]
  [--weights_b net]` (the user runs those; no scheduled round robin).
  Cross-play between parameter-search runs comes later (the user's plan).

## Showdown bot (2026-10-25 and 10-26, draft)

- `src/client.hpp` (bound as `nn/birch_client.cpp`) turns a battle room's
  text and requests into the tokens, request and choices the env gives,
  with the choices from the request alone; `tools/check_client.cpp`
  checks it against the env.
- `nn/showdown.py`: logs in, accepts every gen3ou challenge (or one
  user's, `--accept-from`) with a random team from a packed pool, several
  battles at once, and plays a checkpoint's EMA policy sampled at
  temperature 1 on the CPU. It doesn't challenge: Showdown refuses
  challenges from a new account on a datacenter address. A request is
  answered SETTLE seconds after it arrives, since the live order of log
  and requests is unchecked; if the client can't read a battle, the rest
  is `/choose default`. Raw room text and decisions go to
  `GAMES_DIR/ROOM.{log,jsonl}` for replay through `check_client`.
- Control port (`--control-port`, 127.0.0.1): JSON lines for a harness to
  watch decisions and chat and to steer (`auto`, `propose` with a
  deadline, `manual`); `nn/botctl.py` is its CLI.
- Known gap: `|-activate|...|move: Struggle` isn't parsed (1 of 30
  replayed games).

## Search

- **Ataraxos**: many sampled worlds, a short rollout per (choice, world),
  Q = the mean leaf value. One bad world is one sample among many, so
  coarse determinizations are tolerable. The foe's model of us adds
  nothing here: Q is computed only for our own real choices. It could
  matter for a search over simultaneous moves.
- **IS-MCTS / determinized MCTS** (oak/safari's approach): a deep tree
  over few worlds. A wrong world skews the result more, so this wants the
  fine model. Not planned; the model, the determinizer and the search stay
  separate so a tree search can reuse the first two.

## Testing

- **Public-state comparison** (the user's, 2026-10-22). Every step of a
  rollout, compare the model's template `Battle` + `Durations` against the
  true ones, masked to the public fields. Durations must match exactly.
  Early Bird is banned in these tests, so sleep can be compared through
  the `Durations` sleep field. The user is working on a way to handle
  Early Bird; until then, wait. Together with the divergence test, this
  checks that the model tracks both the public and the private
  information.
- **Determinization replay** (the user's idea, 2026-10-21; the details
  are draft, not approved). Play a true battle to some point, usually
  its end. Sample k **determinizations** from player p's model there.
  Each must be consistent with p's history: replaying the battle from
  turn 0 in that world, with both players' recorded choices and the random
  outcomes forced to the observed ones (hoenn's calc overrides), gives the
  same `view(p)` bytes as the true battle. The soundness checks ask
  whether the truth stays in the model's sets; this one asks the reverse,
  whether what the model lets through could have produced the history.
  A rule that gives a failure the wrong cause (Imprison, Mimic, Sketch)
  rules out the truth, so the soundness checks catch it; the replay
  catches rules that are too loose.
  Open:
  - A determinization is the world now; the replay needs the starting
    sets (the item before it was eaten or Knocked Off, the moveset before
    Mimic or Sketch). So the sampler has to give the starting sets too, or
    the test samples them itself.
  - What counts as a failure. Both models are outer bounds (independent
    domains; the coarse stats more so), so some samples will be
    inconsistent, and the determinizer rejects those. Options: report the
    rate per model, or require 0 failures after the determinizer's
    rejection.
- **Divergence test** (the user's idea, 2026-10-21; the details are draft,
  not approved). The completeness half of soundness: soundness says the
  truth A stays in the model; this says a value B the history rules out
  leaves it. Worlds A and B differ in one field of one set (item, ability,
  a move). Play a rollout in A with fixed choices. Match it in B as hoenn's
  realizability test does (`check_showdown`, hoenn `docs/TESTING.md`): per
  turn, the same choices, `update` rerun from fresh seeds and
  `randomize_hidden` until B's `view(p)` equals A's, up to a try cap (the
  user's, 2026-10-21). The first turn no try matches is a divergence; the
  field's domain on A's log must rule B out there (the user's,
  2026-10-21). Any swap, whatever the cause of its divergence (Leftovers'
  message, Choice Band's damage): a divergence the model misses is a
  failure, fixed by an observation rule or, for stats, by the stat model
  ruling out B's worlds and so B's bit (the user's, 2026-10-21). Stat
  tracking comes last, so stat-caused failures are expected until then.
  False divergences (the cap missing a rare branch, or the first matched
  B path dead-ending) are handled as they show up (the user's,
  2026-10-21). Before the tracker exists, the divergences alone, by field
  and first differing message, list the observations it must handle.
  `tools/check_divergence.cpp GAMES SEED TRIES`: B on P2's set, viewer P1;
  A and B the real value and one drawn from the field's observation under
  `None`, either way round. P1 observes the view, the Result and its own
  legal choices (the request). Each update's first try is A's own branch
  (A's RNG, A's `Actions` through `Calc`); without it, a random match
  leaves a different exact HP behind the same percent and fails later.
  When A's foe choice isn't legal in B, tries pick B's at random. The
  model is the observations' constructors until the tracker exists, so
  every divergence fails. 2000 games, seed 1, 1000 tries (2026-10-21):
  1401 diverged (item 762 of 882, ability 89 of 250, move 550 of 868);
  the top causes are a move used, Leftovers, damage, P1's choices
  (Arena Trap), Natural Cure.

## Status

Built and checked, every checker at 0 failures (the tracker doesn't exist
yet; each checker's header says what it checks):

- `model/`: `stats_fine.hpp` (`check_stats_fine`, `check_stat_keys`,
  `check_as_attacker`, `check_as_defender`), `spread_sampler.hpp`
  (`check_spread_sampler`), `validator.hpp` (`check_validator` against
  Node's validator, regenerated at hoenn's Showdown pin c0845f3), the
  observation fields and learnsets (`check_obs`, `check_move_obs`).
  Experiments: `rollout_spreads`, `ban_resolution`, `check_divergence`.
- `src/obs.hpp` and `src/bookkeeping.hpp` (draft), `check_bookkeeping`:
  only Durations `disable` (23 in 20,000 games, seed 2) and
  `volatiles.infatuated` (2, one game, not looked at) differ. Interface:
  one `Bookkeeping` per stream, updated in place: per update, `obs =
  split(bytes)`, `bk.update(obs, history)`, then `history.push_back(obs)`;
  copy it to branch. Not tracked yet:
  hoenn's `Side::truant_turn`, `attract_source`, which the public-state
  template will need. Since 2026-10-28 it also keeps the item held and the
  active's ability as the log names them, `knocked_off`, and `sets`: each
  Pokémon's starting set as far as the log shows it (`KnownSet`); none of
  it reaches the state tokens.
  **PP** (the user's ask, 2026-10-28): every seen move's `pp`, party and
  active, as max PP (3 PP Ups) less what the log shows paid, by hoenn's
  rules (Pressure shown; a called move's Pressure PP from its caller, so
  Sleep Talk pays 2 into Pressure, as Showdown's gen3 `useMove`; Spite,
  Grudge, Leppa, `|cant|` for no PP). Like the foe's HP in a view, it's
  fake where the log hides Pressure (the foe's split line, Skill Swap,
  Transform), always undercounting. Checked exactly in the omniscient
  stream, as a bound in the views (0.8% of view PP off). `DUMP=game`
  prints a game's log. **Sleep** (the user's, 2026-10-28): `Durations`'
  sleep count as hoenn's, stepped 1 a `|cant|slp` as if no Early Bird,
  Sleep Talk and Snore turns given back on leaving (skippedTime); checked
  as a bound (bookkeeping ≤ truth): 1,263 of 19.6M counts off in 20,000
  games, all Early Bird (Traced included).
- `src/determinizer.hpp` (draft, 2026-10-28, the user's design): the foe's
  team drawn uniformly from the pool teams nearest `sets` (distance: seen
  Pokémon no set can be, by maximum matching). `check_bookkeeping` checks
  the true team stays at 0. On the 320 OU sample teams, random self-play:
  88 teams nearest at turn 1, 3.8 at turn 5, 1.4 at turn 10.
- `text_parser.hpp` (`check_text_parser`), `client.hpp`
  (`check_client`), the hits read off the log (`check_log_hits`).
- Training: `nn/test_*.py` all pass; torch is in `~/oak/.venv` on the
  laptop (build `birch_env` with the system pybind11, both Python 3.14).
  Not tried: DDP.

First 4090 rental (from 2026-10-25; `runs/` goes to the HF repo
`opencover/birch-runs` every 20 min via `nn/box/hf_sync.sh`):

- Short runs A–C on the 50 sample teams reached ~0.9 against random in
  60–80 iterations.
- **D**: the HistoryNet on the corpus, `games_per_iter` 2048, `lr_ceil`
  3e-4, `team_eta` 0; stopped at ckpt 2275. Against MaxDamage
  (`eval_net/`) 0.29 at iteration 100 and 0.853 at 500. h2h (EMA): 2275 vs
  1050 0.664, 2275 vs 1650 0.545. D and cs1 trained on 4,505 of the
  4,863 corpus teams: 358, gen 9 builder exports, have a `Tera Type:`
  line that hoenn's parser rejected before 5bdac90 (2026-10-26). From
  5bdac90 all 4,863 parse.
- **cs1**: the causal net on the corpus (`--size cs --battles 8192
  --games_per_iter 2048 --microbatch 2048 --lr_ceil 3e-4 --team_eta 0
  --compile 1`), from 2026-10-26, ~5 s an iteration.
- **The box's hoenn stays at cdcd5db until cs1 is done** (the user's,
  2026-10-26): with 5bdac90 the pool grows to 4,863, a 4,505-team
  checkpoint won't resume (`train.py` refuses a pool of another size), and
  pool indices shift (the new teams fall among the old). The next run
  starts fresh on the full pool.
- **Measured** (4090, 2026-10-25 and 10-26; the pre-rental estimates
  and `nn/sizing/` were removed 2026-10-26, in git history):

  | | HistoryNet (21.2M) | cs (4.68M) |
  |---|---:|---:|
  | Env | 2.48M decisions/s, 16 threads | 0.58M on 8 threads with state tokens (1.38M without) |
  | Actor | 9–14k eager; ~26k compiled + grouped, plateau at 4096 battles | 78k eager, 130k CUDA-graphed at 8192 battles (135k at 16384) |
  | Learner, ~150k decisions | 8.19 s (7.7 GB) | 2.43 s (16.4 GB) bench; 4.2–6.0 s in the loop |

  Also benched (2026-10-26, same data): S1, a HistoryNet shrunk to 4.78M,
  6.34 s learner; R, a GRU over summaries (d 192 or 256), 2.40–3.46 s
  learner and up to 104k decisions/s eager actor. The HistoryNet's
  microbatch: 256 is 8.5 GB, 512 is 14.8 GB, 1024 runs out of memory (full
  history). bf16 against fp32 log-prob gap: 1.3e-2.
- The bot plays on Showdown as "birch's brew" with D ckpt2275's EMA.

CI (`.github/workflows/test.yml`): `check_text_parser`, 20,000 games,
against pokemon-labs/hoenn at `HOENN_COMMIT` (5bdac90). Bump the pin
after the checkers pass against a newer hoenn.

Next for training (open): the learner is still bound by the CPU issuing
kernels; either fewer, bigger passes (free the actor's 7.2 GB of
CUDA-graph pools for a larger microbatch) or learner CUDA graphs.

Next for the model (the user's, 2026-10-22): feed `as_defender` into
`rollout_spreads` and `ban_resolution`; then the tracker, public state
included, with the public-state comparison and the divergence test as
guides (rules for the divergences from the top; stats last). The old
"Next" items still stand: known-fraction HP changes (Leftovers, Spikes,
recoil, Seismic Toss, ...) fed into `as_defender`'s chain, (HP, Def, SpD)
cells so physical and special hits share the carry, Speed from move
order.

## Prior work

- **Ataraxos** (Sokota et al., arXiv 2511.07312): Stratego. Regularized
  self-play (reverse KL to a magnet), a belief net trained afterwards, and
  test-time search by rollouts in sampled worlds. The template for phases
  1 and 3 of `docs/RL.md`.
- **Metamon** (Grigsby et al., 2025, "Human-level competitive Pokémon via
  scalable offline RL with transformers"): Showdown gens 1-4, offline RL
  from replays, no search. It parses the log into a per-turn observation
  (roughly the bot's team, the foe's active Pokémon and the choices) under
  a sequence model over turns. From memory; check the paper before citing
  details.
- **oak / safari** (Gen 1, `~/oak`, safari's `client.py`): a tracker over
  Showdown text into an `oak.Battle`, determinized by writing sampled sets
  into it, then search. Fine for Gen 1, where almost nothing is hidden. In
  Gen 3 a template `Battle` can hold only the public state; the hidden
  sets need the observation fields (the user's, 2026-10-20 and 10-22).

## Archive

The pre-restart work is the local branch `feasible-spreads-doc`
(`git archive feasible-spreads-doc | tar -x -C <scratch dir>`; its notes:
`git show feasible-spreads-doc:CLAUDE.md`, reference sections copied to
`docs/tracker_notes.md`). Migrated and done 2026-10-22. Left there on
purpose: `parsed_battle.hpp` and `check_parsed_battle`, a one-player
template superseded by "The model", whose switch, Baton Pass and PP rules
(Pressure, called moves, Mimic, Sketch, Transform, Spite, Leppa, Grudge)
are worth reading when the public-state tracker gets there;
`stat_features.hpp` (features get redesigned); `docs/feasible_spreads/`;
the old decisions on IVs 0 or 31, product keys, and bounding as if no
silent item were held.

## Decided

Decisions in the sections above carry their dates. The rest:

- Kept from the old branch: the tracker reads hoenn's binary log through
  `view.hpp`, and Showdown text is parsed into the same bytes; C++
  headers; PP as an interval per slot; sleep as attempts while Early Bird
  is possible.
- Formats (the user's, 2026-10-21): every gen 3 singles format Showdown
  has, each setting its banlist; OU, UU, Ubers, RU and NU first; the user
  supplies the bans. OU's Baton Pass Clause correlates a side's Pokémon
  and comes later. Hackmons and Custom: every set legal, no clauses.

## Open choices

1. **Requests and the model** (2026-10-22). At 06:06 the user said
   requests no longer update the model: models summarize public signals,
   and private information is used with the model only when determinizing
   (both players' so the actions match, Ataraxos; neither's for IS-MCTS's
   counterfactual worlds). Later the same day, 1-player models take the
   split log and the request. Which holds? (Later still, the Obs design
   has the request produce Obs too, which reads as the second.)
2. **Coarse model in training** (Claude's reading, unconfirmed): earlier
   the coarse model was for features in training too (2026-10-21); now
   the 2-player model gives training's features. Does it replace the
   coarse model there?
3. Asked 2026-10-21, not yet answered (recommendation first):
   - Multi-hit moves: keep them as per-hit evidence (the tracker applies a
     mid-loop burn, Rage, a Substitute break, Focus Band or Endure between
     hits), or drop them (sound, but loses Bonemerang Marowak).
   - Beat Up: no spread evidence; store its hits as observations now.
     Whether unrevealed foe species are modelled is the user's call.
   - Hidden Power's power has no evidence once its damage is ignored:
     drop it from the field and let the sampler get it from the IVs.
   - `ItemObs` and Knock Off (restated 2026-10-25: hoenn removed
     `Item::KnockedOff`; Knock Off leaves `Item::None` and
     `Side::knocked_off` marks the Pokémon, which can take an item again
     by Trick or Thief and drops it at switch-in, as Showdown c0845f3).
     Claude's recommendation: `ItemObs` is the starting item, and the
     current item and `knocked_off` are public state.
   - The spread sampler is `long double` (12 ms to build on full sets,
     26 µs a sample); `double` is 4-5× faster but `soft(λ)` below about
     0.004 underflows into full budget only.
4. Raised 2026-10-21, not decided: a prior from `teams/ou` spreads; a
   joint item × nature line in `rollout_spreads`; assuming no Choice Band
   or type item under `Competitive` (see `ban_resolution`).
5. The moveset questions under "Movesets".

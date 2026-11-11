# OVO: tabula rasa ADV 1v1 (draft, 2026-11-10)

## Goal

Attack Smogon's ADV 1v1 format (bring 3, pick 1) tabula rasa. **user's**

The plan in two parts (**user's**):

- **Perfect-info 1v1 self-play** on hoenn's `1v1` branch (`hoenn::ovo`,
  `src/ovo/`): one Pokémon a side, no switching, both sets known. A net
  trained by self-play with root search (the rest of this doc).
- **Bayesian game solving on IS-MCTS** for the real format, where the foe's
  three Pokémon, their sets and the pick are hidden, using the perfect-info
  net in the sampled worlds. Not designed yet (see Open).

Parallel to the singles work (`cs`), on main.

Marks: **user's** (decided by the user), **Claude's** (proposed, not
confirmed), **open** (not decided).

## Decided

### Game

- hoenn's `ovo` engine: `Set` (what no move writes, shared) and `Battle`
  (what copies). `ovo::MAX_CHOICES` is 4, so the joint matrix is at most
  4×4. Requests are Move, or Pass at turn 0. **user's**
- Perfect information: the net sees both sides' sets and the battle, except
  the counters Showdown hides (see Net). **user's**

### Net

- A transformer over a fixed-size representation of the battle: no history,
  no per-battle cache. **user's**
- Small, to maximize games/s: the domain is simple and trajectories short.
  **user's** (size and architecture: open, see Net architecture below)
- Input: the battle and its durations minus what is hidden. The layout
  matters little. In ovo there is no `Durations`; the hidden counters are in
  `Volatiles` (`confusion`, `encore_timer`, `disable_timer`, `wrapped`).
  **user's** (exactly what "hidden" covers: to confirm)
- One forward takes the full battle and gives both players' policies and
  one value. **user's**
- Value head: W/D/L from P1's side, trained by cross-entropy on game
  outcomes. **user's**

### Inference

- On the GPU, batched from Python. **user's**
- Stateless. A non-search decision is one call for both players. A search
  decision is that call plus the rollouts' calls. **user's**
- A rollout is just another battle in the lockstep batch: same input
  shape, same forward. Games and rollout clones share the env's slots, and
  each gather batches every slot that needs a forward. A search turn's game
  waits until its rollouts are back while other games keep stepping.
  **Claude's**

### Search

- On each decision, with probability p, search. **user's**
- No tree: rollouts from the root only. Each rollout forces a joint action
  (i, j), plays out, and adds its result to cell (i, j). **user's**
- Rollout depth 1: play the forced joint action for one turn, then read the
  value net's W + D/2 at that state (the outcome if the game ended). One
  forward per rollout. **user's**
- Joint actions are drawn k times from the priors mixed with uniform noise,
  not a sweep (as in oak). **user's**
- Each cell stores its mean expected score in [0, 1] (win 1, draw 0.5,
  loss 0) and its rollout count. **user's**
- One MMD update per player, against the other player's prior, gives the
  updated policies π1* and π2*. **user's**
- The empirical value is derived from the matrix as p1*ᵀ Q̂ p2*. **user's**
- Rollout end states are not training data. **user's**

### Data

- Trajectories are kept, grouped by game, so plain policy gradient works at
  p = 0. **user's**
- The data must support all of these without slowing any of them, the
  simple ones first: **user's**
  - cross-entropy on search updates only, with no PPO (one of the first
    setups to try);
  - plain policy gradient at p = 0;
  - PPO (Ataraxos style) with the search policy as the magnet;
  - later, other losses on Q̂ (for example exploitability of the net's
    policy against it).
- With no history, a trajectory matters only for its targets (outcome,
  TD(λ), advantages), computed once when its game ends. After that every
  step is an independent fixed-shape sample, and each setup draws index
  batches from the same arrays. **Claude's**
- Search fields per step: **user's**

  | Field | Shape |
  |---|---|
  | search flag | 1 |
  | Q̂: mean expected score per cell | 4×4 floats |
  | rollout count per cell | 4×4 |
  | π1*, π2* | 2×4 floats |

- Mixing in the empirical value: regress W + D/2 toward p1*ᵀ Q̂ p2* as an
  extra loss. Cross-entropy on outcomes stays, since the extra term doesn't
  pin down the triple. **user's**

From Q̂, the counts and the stored priors you can recompute: the plain
rollout mean (Σ n·Q / Σ n), the value under the priors or under any policy
pair, an equilibrium or regularized-equilibrium value, π* with another η,
estimator or shrinkage, and exploitability against Q̂. What is lost is the
spread within a cell (draws make the mean not determine it). Counts cover
shrinkage and pessimism; no second moments are stored.

### Out of scope

- Teams (where single sets come from, Exp3): part of the larger RL setup.
  **user's**

## Proposed, not confirmed

Other per-step fields (**Claude's**):

| Field | Shape | Used by |
|---|---|---|
| state encoding | fixed int16s | all |
| legal mask, choice count per side | 2×4, 2 | all (count 1: that side out of policy losses) |
| net prior at act time | 2×4 floats | PPO (KL to data policy), MMD recompute |
| net value at act time | 3 | TD(λ), diagnostics |
| behavior policy actually sampled from | 2×4 floats | PG ratios (on a search turn, the search policy) |
| actions played | 2 | PG |

Per game: outcome, capped, set ids and draw probabilities (Exp3), seed.

Values are stored from P1's side; P2's is flipped.

## Net architecture (open)

The input is ~11 fixed tokens, so attention itself is cheap (11² per
layer). At this size what limits speed is the count of kernels and small
matrix multiplies per forward. With CUDA graphs most launch overhead goes
away, so the gaps may be smaller than they look: bench, don't assume.

1. **Flat MLP:** embed the categorical fields (species, moves, items,
   abilities, types, status), concatenate with the numeric ones, 2-3 dense
   layers. Fewest kernels. Move slots are fixed positions (the same move in
   two slots is learned twice unless slots are sorted or shuffled), and the
   per-move policy is less natural.
2. **Shared per-move net** (**Claude's** pick): one shared MLP encodes each
   of the 8 move slots, another each side's Pokémon and battle state into a
   summary; a move's logit is f(move embedding, own summary, foe summary),
   the value f(both summaries, field). Keeps the transformer's shared
   weights over move slots and per-move logits; drops attention, layer
   norms and the extra passes. Foe-move interaction only goes through the
   summaries, probably enough one Pokémon a side.
3. **Cached `Set` embedding:** `Set` never changes in a game and rollouts
   share it, so its embedding could be computed once per game and each step
   run only the `Battle` fields. Possibly the largest saving, but it breaks
   the stateless decision. A stateless version: precompute per-move and
   per-species feature tables so embedding them is a plain gather.
4. **Any architecture:** fp16/bf16 inference, CUDA graphs on the forward,
   encoding in C++ straight into a pinned buffer.

Bench: 2 against a same-width transformer and against 1, batch 4k-32k,
CUDA graphs on, states/s, then whether 2 loses anything in training loss.
First guess at size: width 64-128, 2-4 layers, 0.1-0.5M parameters (cs is
4.68M). Nothing measured.

Speed notes: engine ~400 ns a turn, ~11.6 turns a game (hoenn
`docs/OPTIMIZATION.md`, `bench --ovo`, `teams/ou`), so ~5 µs of engine a
game per core. Throughput comes from how many slots each gather fills:
thousands of games plus their rollout clones in lockstep (depth-1 rollouts
add one state each).

## Open

1. **The ADV 1v1 layer:** how the Bayesian game is set up and solved on
   IS-MCTS (the pick from three at team preview, the foe's hidden sets,
   which beliefs, where the perfect-info net's value is used); the format's
   rules and bans (not checked here).
2. **Net architecture and size** (above), and whether option 3's cache is
   allowed.
3. **Magnet:** with the magnet at the prior, one MMD step from the prior is
   the closed form p1 ∝ π1 · exp(η/(1+αη) · Q̂π2), and α only rescales η.
   α matters only with a separate magnet (for example a slow magnet net).
4. **Stored encoding vs raw battle:** store the encoded state, the raw
   `ovo::Battle` plus set ids, or both (Claude's pick: both; the Battle is
   168 bytes).
5. **The proposed per-step fields above.**

Deferred (**user's**): update parameters (η, shrinkage of low-count cells
toward the root value, pessimism κ); the move played on a search turn (π*
or the prior); p and k; side-swap augmentation at train time; seeding the
search and starting states (random starting states first).

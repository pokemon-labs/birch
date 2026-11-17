# OVO: tabula rasa ADV 1v1

Draft, 2026-11-12. Everything here is the user's decision, except what is
marked *proposed* (Claude's, not yet confirmed). The undecided questions
are collected at the end.

## The plan

Attack Smogon's ADV 1v1 (bring 3, pick 1) from nothing, in two stages:

1. **Pure 1v1.** One Pokémon a side, no switching, both sets known. A
   battle net learns to play by self-play with a light root search, and a
   build net plus a pool of cached sets learn what to bring. This document
   is about this stage.
2. **Bring 3, pick 1.** Take the sets and nets from stage 1 and solve the
   real format, where the foe's sets and pick are hidden, by Bayesian game
   solving on IS-MCTS. Not designed yet.

It runs parallel to the singles work, on main.

## The game

Hoenn's `ovo` engine (`src/ovo/`): a `Set` holds what no move writes, a
`Battle` holds what changes. A player has at most 4 choices, so a turn is
at most a 4×4 matrix. Requests are Move, or Pass at turn 0.

Both players see both sets and the whole battle, minus the counters
Showdown hides (in ovo these live in `Volatiles`: `confusion`,
`encore_timer`, `disable_timer`, `wrapped`). Exactly what counts as hidden
is still to confirm.

## The battle net

- Small and fast: the domain is simple and games are short (~12 turns), so
  games per second is what matters.
- A transformer over a fixed-size picture of the battle. No history, no
  per-battle cache; the layout of the input matters little.
- One forward takes the whole battle and returns both players' policies
  and one value.
- The value is W/D/L from P1's side, trained by cross-entropy on game
  outcomes.
- Inference is on the GPU, batched from Python, and stateless: a normal
  decision is one call for both players.

*Proposed:* a rollout is just another battle in the lockstep batch (same
input, same forward). Games and rollout clones share the env's slots; a
game that is searching waits for its rollouts while the others keep
stepping.

## Search

On each decision, with probability $p$, search:

- No tree. Each rollout forces a joint action $(i, j)$ from the root,
  plays one turn, and reads the value net's $W + D/2$ there (or the result
  if the game ended). One forward per rollout.
- Joint actions are drawn $k$ times from the priors mixed with uniform
  noise, not swept (as in oak).
- Each cell $(i, j)$ keeps its mean score in $[0, 1]$ and its rollout
  count: the matrix $\hat Q$.
- One MMD update per player, against the other's prior, gives the search
  policies $\pi_1^*$ and $\pi_2^*$. The search's value is
  $\pi_1^{*\top} \hat Q \, \pi_2^*$.
- Rollout end states are not training data.

## Data

Trajectories are kept, grouped by game. The same data has to serve all of
these without slowing any, simplest first:

- cross-entropy on the search policies alone, no PPO (one of the first
  things to try);
- plain policy gradient at $p = 0$;
- PPO, Ataraxos style, with the search policy as the magnet;
- later, other losses on $\hat Q$ (for example the net's exploitability
  against it).

A searched step stores a flag, $\hat Q$ (4×4), the counts (4×4) and
$\pi_1^*, \pi_2^*$ (2×4). That is enough to recompute anything later: the
plain rollout mean, the value under any policy pair, $\pi^*$ with another
step size or shrinkage, exploitability. Only the spread inside a cell is
lost.

The search's value is also mixed into training: regress $W + D/2$ toward
$\pi_1^{*\top} \hat Q \, \pi_2^*$ as an extra loss, keeping the
cross-entropy on outcomes.

*Proposed:* with no history, a trajectory matters only for its targets
(outcome, TD(λ), advantages), computed once when the game ends. After
that each step is an independent fixed-shape sample. Each step would also
store:

| Field | Shape | For |
|---|---|---|
| state encoding | fixed int16s | everything |
| legal mask, choice count per side | 2×4, 2 | everything |
| net prior at act time | 2×4 | PPO, recomputing MMD |
| net value at act time | 3 | TD(λ), diagnostics |
| policy actually sampled from | 2×4 | policy-gradient ratios |
| actions played | 2 | policy gradient |

and each game its outcome, whether it was capped, the sets and the seed.
Values are stored from P1's side.

## Teambuilding

In pure 1v1 a team is one set. The sets found here are the raw material
for bring 3 pick 1.

### The idea

- A **build net** generates sets, trained by PPO with Ataraxos's
  regularization.
- A **pool** caches the good sets. Each has a visit count and an
  exponential weight, and the pool keeps a pairwise W/D/L record.
  Membership is gated by the weights and an entropy requirement. The main
  worry is collapse.
- Sets from the build net play sets from the pool, and those games also
  train the battle net.
- The build net's reward is the game's result, or the battle net's
  evaluation at turn 1.
- Battling 1v1 is easy and matchups are often one-sided, so the battle
  net should learn fast. Compute goes to the build net and the pool: one
  played game per build-net trajectory.
- Each loop has two phases. The first is the Ataraxos loop, training both
  nets together. The second refines the pool with A/B tests of one or a
  few changes to a set.
- A set can enter the pool three ways: sampled from the build net, a
  perturbation of a good pool set, or found by tree search in phase 2.

### How it could work (*proposed*)

The rest of this section is Claude's proposal for the math.

Scores are $1$, $\tfrac12$, $0$ for win, draw, loss. $V(c, j)$ is the
battle net's $W + D/2$ at turn 1 for set $c$ against set $j$. $z$ is the
score of a game actually played. $\sigma$ is the pool's weights.

**The reward.** A new set $c$ plays one game, against a pool set $j_0$.
The battle net also scores it against $m$ pool sets, which costs $m$
forwards and no games ($m$ is a setting; $m = 1$ is just the game):

$$
r(c) = \frac{1}{m} \sum_{k=1}^{m} V(c, j_k)
     + \lambda \bigl( z - V(c, j_0) \bigr),
\qquad j_k \sim \sigma, \quad j_0 = j_1 .
$$

The first term is the net's opinion; the second corrects it with what
really happened. With $\lambda = 1$ the reward is right on average even
where the net is wrong, so the build net can't profit from fooling it
(which is what happened to the matchup net in the old teambuilder). The
net only makes the reward less noisy.

**The pool's payoffs.** For each pair, the net's value, corrected by the
average surprise $\bar r_{ij}$ (the mean of $z - V$) in the $n_{ij}$
games they have played. Old games fade, since the battle net improves:

$$
\hat A_{ij} = V(i, j) + \frac{n_{ij}}{n_{ij} + \kappa}\, \bar r_{ij} .
$$

**The weights.** $\sigma$ is the equilibrium of the pool playing itself,
softened by a temperature $\tau$: a set gets weight for doing well against
the sets that have weight.

$$
\sigma_i \propto \exp\!\left( \frac{(\hat A \sigma)_i - \tfrac12}{\tau} \right)
$$

It is found with the same MMD step the search uses. Because the net fills
in every pair, this replaces Exp3 and its $1/p$ corrections.

**The entropy requirement.** Keep at least some number of effective
opponents, say 32: $H(\sigma) \ge H_{\min}$. If the entropy falls below
that, raise $\tau$; if it's above, lower it.

**Duplicates.** Entropy alone isn't enough: fifty copies of nearly the
same set look diverse to it (the old teambuilder ended up with 56 Choice
Band Raikou in 60 slots). Two sets count as the same when they do equally
well against everything:

$$
\sum_j \sigma_j \, \bigl| \hat A_{cj} - \hat A_{ij} \bigr| < \varepsilon ,
$$

and only the better one stays. What survives is sets that are good in
different ways, which is what bring 3 pick 1 needs.

**Getting in.** A set that beats the pool's mix is something the pool is
missing. It gets $T$ trial games, and joins if its score against $\sigma$
is confidently above a half:

$$
\tilde s_c = \sum_j \sigma_j \hat A_{cj}
           + \frac{1}{T} \sum_{t=1}^{T} \bigl( z_t - V(c, j_t) \bigr),
\qquad \operatorname{LCB}(\tilde s_c) \ge \tfrac12 + \delta .
$$

(The old teambuilder admitted on 8 games and let luck in.)

**Getting out.** When the pool is over its size, the set with the lowest
weight leaves, after a grace period for newcomers.

**Who plays.** Opponents are drawn mostly from $\sigma$, with a small
share going to sets that have been played least. That is what the visit
counts are for.

**Phase 2.** Take a pool set and change one thing: a move, the item, the
nature, the ability, some EVs.

1. Ask the net how each changed set would do against the whole pool. It's
   cheap enough to try every single change.
2. Play the best few for real, the old and new set against the same
   opponent with the same seed, so luck mostly cancels.
3. If the new set is confidently better, it replaces the old one.

Tree search is the same over several changes in a row, following the
net's scores and confirming only the end result with games. Search finds
the net's mistakes faster than the build net does, so the games stay
mandatory, and they teach the battle net exactly where it was wrong.

Whichever way a set arrives, it passes the same gate: games, then the
duplicate check.

## Net architecture (open)

The input is about 11 fixed tokens, so attention is cheap; what limits
speed at this size is the number of small kernels per forward. CUDA
graphs remove most of that overhead, so bench before believing any of
this. Nothing below is measured.

1. **Flat MLP.** Embed the fields, concatenate, 2-3 dense layers. Fewest
   kernels, but each move slot is learned separately.
2. **Shared per-move net** (*proposed*). One small MLP encodes each of
   the 8 moves, another each side into a summary; a move's logit comes
   from its embedding and both summaries, the value from the summaries.
   Keeps shared weights across move slots, drops attention.
3. **Cached set embedding.** The `Set` never changes in a game, so embed
   it once. Possibly the biggest saving, but the decision is no longer
   stateless.
4. **Either way:** fp16/bf16, CUDA graphs, encoding in C++ into a pinned
   buffer.

First guess: width 64-128, 2-4 layers, 0.1-0.5M parameters (cs is 4.68M).
The engine is about 5 µs a game per core, so throughput comes from
filling each batch: thousands of games and their rollouts in lockstep.

## Still to decide

**Battle side**

1. The architecture and size, and whether option 3's cache is allowed.
2. The per-step fields proposed under Data, and whether to store the
   encoded state, the raw `ovo::Battle` (168 bytes), or both (*proposed:*
   both).
3. The magnet. With the magnet at the prior, one MMD step is
   $p_1 \propto \pi_1 \exp\bigl(\tfrac{\eta}{1 + \alpha\eta}\, \hat Q \pi_2\bigr)$
   and $\alpha$ only rescales $\eta$; it matters only with a separate
   magnet, such as a slow net.
4. Deferred: $\eta$, shrinkage and pessimism for thin cells; whether a
   search turn plays $\pi^*$ or the prior; $p$ and $k$; side-swap
   augmentation; search seeding and starting states (random first).

**Teambuilding**

5. The proposal above as a whole, in particular the softened equilibrium
   in place of Exp3.
6. The settings: $m$, $\lambda$, $H_{\min}$, $\varepsilon$, $\delta$, $T$,
   the pool's size, the grace period, how fast records fade. Guesses so
   far: a pool of 256, 32 effective opponents, 64 trial games.
7. Phase 2: its share of compute, which changes are allowed, replace or
   add.
8. Whether the pool is also taught back to the build net. It would
   improve the generator but pull it toward the pool, against the
   anti-collapse goal.
9. The start: warm the battle net up on random sets, then fill the first
   pool from the build net.
10. Whether the battle net really learns fast enough. Unmeasured; if it
    lags, the reward is noisier but still correct.

**Later**

11. Bring 3 pick 1: how the Bayesian game is set up and solved, and the
    format's rules and bans (not checked).

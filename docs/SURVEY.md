# Training against Ataraxos, and a parameter survey (2026-10-24, draft)

Three sources compared: the paper (`docs/ataraxos.pdf`, Methods and
S3.1–S3.4), its code (`~/stratego/pyengine/core/rl.py`, `buffer.py`,
`scripts/train/rl_main.py`), and ours (`python/rl/train.py`, `buffer.py`,
`actor.py`, `teams.py`, `policy.py`). Numbers marked *est.* are unmeasured
(no GPU then; measured numbers are in CLAUDE.md, "Status", "Measured").

**Defaults changed since (2026-10-25; CLAUDE.md, "Training").** "Ours"
below means the 2026-10-24 code. Now: `games_per_iter` 16384, `minibatch`
6144, EMA 0.99, `temperature_floor` 0.005, schedules stepped per 5e6
trained decisions rather than per iteration, and `max_turns` 200 with
capped games dropped. The causal net's value head is W/D/L. Random play
averages 74 decisions a side at the 200 cap, not 38.

## What all three share

- Clipped PPO (ε 0.2) + 0.1 · reverse KL to the data policy (full
  distribution) + α_t · reverse KL to the magnet, α_t = 0.05 / iter^0.3.
  Policy and value losses weighted 1:1.
- Terminal rewards, γ 1; λ 0.8 for value targets, 0.5 for advantages, on
  the [−1, 1] scale. Filter: keep |Â| ≥ max(0.75 quantile, 0.01).
- One epoch. LR clip(0.5 / iter^1.1, 5e-6, 1e-4), set per iteration.
  Grad-norm clip 0.267. AdamW with weight decay 0 (the paper's Adam).
- EMA 0.999, updated once per iteration, used only for evaluation. The
  actor plays the latest weights. bf16 for acting and learning.
  Key–query policy head.

## Paper vs. its code

1. **Batches per iteration: 202 vs. 200.** The code trains every
   `N_PLAYER * (train_every_per_player − 1)` = 200 steps, on purpose ("to
   support testing against legacy").
2. **Magnet default.** The paper's is a uniform movable piece, then a
   uniform move for it. `RLConfig.uniform_magnet` defaults to True (flat
   uniform); the search scripts default to the hierarchical one. No config
   for the final run is checked in (`pretrained/final_run` has only
   weights), so which one the paper's run used is unverified.
3. **Magnet bounds the paper doesn't give**: ceiling 0.1, floor 0.001. The
   floor is reached only after ~460k iterations (the final run: 42,400).
4. **Filter population.** The code takes the quantile over the whole
   circular buffer, older rows included; the paper says "the data for which
   advantages were estimated".
5. **Evaluation.** The paper evaluates the EMA; the code evaluates both
   the EMA and the current weights. Both final files ship (`.pthw`
   current, `.pthm` EMA); which one the search used against humans isn't
   found.

## Ours vs. both

Roughly by how much each could matter.

1. **Batch size per step.** Paper: 16 GPUs under DDP, each ≤ 384 kept, so
   ~6k kept decisions per step. Ours: `minibatch` 512 on one GPU, same LR
   ceiling and grad clip, so ~10× noisier steps. The paper's ablation
   without distributed training loses Elo. `--microbatch` (gradient
   accumulation, 2026-10-24) makes large `minibatch` possible within
   memory. No DDP.
2. **Iteration size, and so the schedules.** Paper: 1536 envs × 200 steps
   per GPU, ~5M decisions an iteration over 16 GPUs, ~200 steps. Ours
   (*est.*, from random-play lengths): 2048 games ≈ 156k decisions, ~39k
   kept, ~76 steps of 512. About 1/30 of the data an iteration. The LR and
   magnet schedules count iterations, so ours anneal ~30× faster per
   decision. Over a 16 h run (~4000 iterations, ~0.6B decisions, *est.*)
   the magnet reaches 0.004, a value the paper reaches after ~20B
   decisions; counted in the paper's iterations we'd be at ~120, magnet
   0.012, LR still at its ceiling. The paper's "energy reserve": annealing
   too fast gives quick gains, then entropy collapse.
3. **Minibatch composition.** Paper: one batch per simulator step (one
   player's move in every env), spread over many games. Ours: whole
   trajectories, shuffled, so a batch holds many decisions of few games
   (both sides of one game possibly). The cause: a decision's input is the
   summaries of every earlier update of its game (UpdateEncoder outputs,
   trainable), which the learner must recompute with the current weights
   for the ratio, the KLs and the UpdateEncoder's gradients. Grouping
   shares each summary among its game's kept decisions; scattered
   decisions would cost ~L²/8 summaries per game instead of L (~5× at 38
   decisions a side and 1/4 kept). Stratego's input is a fixed board
   encoding plus the last 32 moves, so any position trains alone. Also:
   every decision is summarized, including the ~75% filtered out.
4. **Unfinished games.** Stratego trains every ready row, unfinished games
   included, its λ-returns truncated at the newest row. Ours trains
   finished games only, untruncated, carrying the rest over; each game is
   trained once (those in progress at a resume are dropped).
5. **Draw rule.** The paper's training rule is 100 consecutive
   *battleless* moves (better than 200, the evaluation rule), with a 4000
   cap that "virtually never triggered", and the input shows the rule's
   proximity (n/100). Ours, `max_turns` 100, caps total turns. Whether our
   net sees the turn count or the cap is unchecked.
6. **Value head.** Categorical (win, loss, draw) by cross-entropy vs. one
   logit by BCE on a λ-return of p, a tie worth 1/2 (the user's). The
   advantage scale (2p − 1) matches.
7. **Magnet.** Ours is half moves, half switches, uniform within: the
   paper's hierarchical kind, not the code's flat default.
8. **Setups vs. Exp3.** Paper: a setup transformer by PPO (clip 0.2, KL
   0.1, Monte Carlo advantages, max-entropy bonus 0.1 / iter^0.3 with a
   learned conditional-entropy head, 5 epochs, batch 1024, LR 5e-5, clip
   0.5, its own EMA), 1000 fresh setups per player per GPU each iteration.
   Ours: tabular Exp3, fixed γ 0.1, η γ/K, updated per finished game; no
   annealed entropy term and no KL limit on its update. The draw counts are
   the Nash estimate.
9. **Staleness.** Paper: nearly every row is from the iteration's
   weights. Ours: games carried over began under older weights (about one
   or two iterations at 1024 battles and 2048 games), and the actor's
   summary cache keeps summaries from older weights. The ratio and KL use
   the log-probs actually sampled, so it's accounted for.
10. **Smaller.**
    - Forced (one-choice) requests are answered in C++ by the same
      `choose` (the user's design). The policy loses nothing (π = 1, zero
      gradients); the value head never trains on them and the λ chain
      skips them. Stratego trains on every position.
    - A hidden-illegal pick stays in the trajectory; Stratego has none.
    - Our filter quantile is over the iteration's decisions only.
    - We evaluate only the EMA; `torch.compile` off by default.

## The EMA in short runs

0.999 per iteration averages over the last ~1000 iterations: 2.4% of the
paper's 42,400-iteration run, ~25% of our ~4000-iteration main run, and in
a 1 h survey run (~250 iterations) the EMA is ~78% the initial weights
(0.999^250). Every checkpoint saves `net` and `ema`, so the current
weights can be evaluated after the fact.

## Our defaults' provenance

- RL hyperparameters: Stratego's `RLConfig`, tuned at 16 H100s and ~5M
  decisions an iteration.
- `battles 1024`, `threads 8` (the laptop's cores), `games_per_iter
  2048`, `minibatch 512`: guesses, untested. Phase 1 of the rental plan (`docs/gpu_24h.md`, deleted; in git history)
  re-picks `battles` and `threads`.

## Scale of a serious run (*est.*)

~10k decisions/s acting and training together on one 4090 (the plan's
~15 s per iteration of 156k), real numbers maybe 2–3× either way: ~0.9B
decisions a day. Ataraxos used 208B (~230 days at that rate). How many ADV
OU needs is unknown. A crude scaling by games (Ataraxos ~200M games if a
Stratego self-play game is ~1000 moves, unchecked) gives ~15B decisions,
2–3 weeks on one 4090. An order of magnitude, not a prediction. The 24 h
rental is a measurement and smoke test.

## The survey (Claude's proposal, not approved)

Before it, fix the EMA problem: evaluate the current weights as well
(recommended), or `ema_decay 0.99` for survey runs.

Worth surveying, in order:

1. **LR × batch.** `lr_ceil` 3e-5, 1e-4, 3e-4 at `minibatch 512`; the
   best at 2048 or more (`--microbatch` for memory). Check `grad_norm` in
   Phase 1: if it's always above 0.267, the clip sets the step size.
2. **Filter.** `adv_filt_rate` 0.75 and 0.5; Pokémon is noisier per
   decision, and 0.01 was tuned on Stratego's advantages. `kept` and
   `adv_threshold` show which rule binds.
3. **Iteration size.** `games_per_iter` 1024 and 2048. Entangled with the
   schedules unless they count decisions.
4. **Net size**, if time allows: default (21M) against a mid size, at
   equal wall-clock.

Not in 1 h runs: the magnet coefficient and its annealing (short runs pick
fast annealing, the wrong answer); λs, `kl_coef`, `clip_range` (watch
`kl_data` and `clip_frac`); `max_turns` (watch `ties`); Exp3's γ and η
(hold teams uniform, `--team_gamma 1`, for the survey).

How: single seed, ~45 min each, compared at equal wall-clock, against
`random` and a fixed checkpoint from the baseline run. About six runs
(baseline, two LRs, a large batch, filter 0.5, 1024 games), ~4.5 h:
Phase 2 plus an hour of Phase 3. One seed separates only clear
differences.

## Open (the user's)

1. Evaluate the current weights as well as the EMA, or shorten the decay
   for the survey?
2. How the schedules count: decisions scaled to a planned run length
   (Claude's recommendation), decisions scaled to the paper's 5M an
   iteration, or iterations as now. Not answered yet (2026-10-24).
3. DDP. Not answered yet (2026-10-24).
4. Uniform teams for the survey runs?

# 24 hours on a rented 4090 (Claude's plan, 2026-10-23, draft)

The point of the first rental is to answer three questions, not to train a
strong agent: what the real numbers are (speed, memory), whether the loop
learns, and what to run next time. A rough budget: 16 h of main run is
about 4,000 iterations, or 0.6B decisions (see "Phase 3"). Ataraxos used
208B. So expect the first checkpoint to beat `random` and little more.

Every number below marked *est.* comes from `nn/sizing/SIZES.md` or the CPU smoke
tests (2026-10-23) and is unmeasured on a GPU.

## Before renting (done 2026-10-23)

The smoke tests turned up five gaps; all are closed:

1. **Resume:** `train.py --resume latest` (or a path). It restores
   weights, EMA, optimizer, iteration, Exp3, draw counts and RNGs. Games
   in progress are dropped (the user's), and the env restarts from a seed
   drawn from (seed, iteration). Flags come from the new invocation, so
   anchors can change. Checked by `nn/test_resume.py`. Saves are atomic
   (`.tmp` then rename).
2. **Logging:** `act_s`, `train_s`, `eval_s`, `save_s`, `iter_s`, and on
   CUDA the peak memory per phase (`act_gb`, `train_gb`, `eval_gb`).
3. **`test_train` on the GPU** runs fp32 (`--device cuda`, amp off), so the
   exact check holds. `--amp` reports the bf16 gap without asserting:
   Phase 1's bf16 parity number.
4. **Setup:** `nn/box/push.sh root@HOST PORT` rsyncs birch's working tree
   and hoenn's tracked files (hoenn must be clean; its commit is written
   to `hoenn/COMMIT`), then runs `nn/box/setup.sh` there: compiler,
   torch, numpy and pybind11 if missing, build, GPU and machine
   summary, all five tests. Output goes to `runs/setup.log`. Rehearsed
   with `push.sh local DIR` in a fresh venv with CPU torch (no docker on
   the laptop, so not in a clean container). A g++ older than 13 is
   untested; pick a Ubuntu 24.04 image.
5. **Sync:** `nn/box/sync.sh root@HOST PORT` pulls `runs/` to
   `runs/box/` every 15 min, skipping `.tmp` files. The laptop has to
   stay awake for it.

## Picking the instance

- **Interruptible is now an option**: with resume, a preemption costs the
  time since the last checkpoint. On-demand is still simpler for a first
  rental.
- **One 4090, ≥ 12 vCPUs, ≥ 64 GB RAM, ≥ 100 GB disk.** The GPU is the
  bound; the env needs maybe 4–8 threads at 57k decisions/s (*est.*:
  2.4M/s on 16 threads). The spare cores go to the CPU checkers (Phase 3).
  RAM holds the buffer: 2,048 games × ~76 decisions of tokens per
  iteration, plus the actor's summary cache.
- Check the CUDA driver supports the torch build in `~/oak/.venv` (or
  whichever venv is used), and that bandwidth to the box is fine for
  checkpoint pulls (21M params ≈ 250 MB per checkpoint with optimizer
  and EMA).

## Phase 0: setup and tests (≈ 0:00–0:45)

- `nn/box/push.sh root@HOST PORT`; it ends with "setup ok (cuda)".
  Then start `nn/box/sync.sh root@HOST PORT` on the laptop.
- Read the GPU line in `runs/setup.log`: a power limit below the max
  (some Vast hosts cap it) silently lowers throughput.
- Run training under `tmux` (or `nohup`), so a dropped ssh doesn't kill it.

## Phase 1: measure (≈ 0:45–2:30)

These replace the estimates in `nn/sizing/SIZES.md`. Write every number there
with the date and "measured, 4090".

1. **Learner memory and time per minibatch** at default size, bf16:
   minibatch 64, 128, 256, 512, 1024. Record peak memory, time per step,
   decisions summarized per step. On CPU in fp32, 86 decisions took
   +0.72 GB and memory grew faster than linear (*est.*), so 512 may or may
   not fit in 24 GB. Pick the largest that leaves ~20% headroom.
   If 512 doesn't fit, `--microbatch` (the largest that fits) keeps
   `--minibatch` as the step's size by accumulating gradients
   (2026-10-24). The other fixes (summarize only the history the kept
   decisions need; activation checkpointing) are design choices for the
   user, not something to change on the clock.
2. **Actor throughput** against `battles` (256, 1024, 4096, 8192) and
   threads (4, 8, 12): decisions/s, GPU utilization. Compare with the
   57k *est.*
3. **`--compile`** on and off, for both actor and learner. Note the
   compile time and any recompiles (variable shapes may recompile every
   batch, which would make it a loss).
4. **bf16 parity:** the actor's log-probs in bf16 against fp32 on the
   same decisions. A large gap biases the PPO ratio.
5. **Iteration time breakdown** at the chosen settings: act / train /
   eval. *Est.* for `games_per_iter 2048`: ~156k decisions, ~3 s acting
   and ~10 s training (3× forward cost over every summarized decision),
   so ~15 s an iteration. If acting and training are each half of the
   wall time, overlapping them is the next speed-up (for later, not this
   rental).

## Phase 2: does it learn? (≈ 2:30–5:30)

Three short runs of about 1 h each, one at a time (one GPU; running them
together muddies the speed numbers). Same seed, OU team pool, eval
against `random` every 10 iterations with 512 battles.

| Run | Change from default |
|---|---|
| A | none (`lr_ceil 1e-4`) |
| B | `lr_ceil 3e-4` |
| C | `lr_ceil 3e-4`, `games_per_iter 1024` (twice the updates per game) |

What to watch, and the bar for "it learns":

- `eval/random` above 0.65 within the hour, rising. (Untrained it sits
  around 0.5–0.57.)
- `value_loss` below 0.693 (better than a coin) and falling.
- `entropy` falling slowly, not collapsing. `kl_data` and `clip_frac`
  above zero but small: `clip_frac` at 0 for every iteration (as in the
  CPU smoke run) means the step is too small to matter.
- `ties`: 15–25% at the 100-turn cap in the tiny CPU run. This should drop
  as the policy stops stalling. If it doesn't, the reward is mostly ties
  and the cap needs a look.
- `teams/p_eff` drifting down from the pool size; not collapsing to one
  team in an hour.

Kill a run early if `eval/random` is flat after 30 min, or loss goes NaN.
Pick the main run's config from the best of A–C. If none learns, spend
the rest of the day debugging, not training: a long run of a loop that
doesn't learn is the most expensive mistake available.

**The schedules are a known risk.** `lr` and `temperature` decay by
iteration count, with stratego's constants, and our iterations are a
different size. With the defaults, lr stays at its ceiling for about
2,300 iterations and the magnet weight falls to about 0.004 by iteration
4,000. Fine for 24 h, but write it down when reading the curves.

## Phase 3: main run (≈ 5:30–22:30)

- The chosen config, default size, `save_every` set to every ~30 min,
  `eval_every` to every ~15 min (eval at 512 battles is cheap next to
  training), anchors `random` plus the best Phase 2 checkpoint.
- At 4 h and 10 h, stop and `--resume latest` with the latest checkpoints
  added to `--anchors`, so progress is measured against itself, not just
  `random`.
- Sync `runs/` every 15 min.
- **Spare CPU cores in the meantime.** The GPU is the bound, so most
  cores sit idle. Run the CPU checkers under `nice -n 19`, pinned with
  `taskset` away from the env threads, and check that training
  throughput doesn't drop:
  - `check_divergence` at a much larger scale than 2,000 games, to rank
    the observations the tracker must handle next;
  - `check_text_parser` and `check_log_hits` at seeds not run yet;
  - `fuzz_validator` + `check_validator` beyond 300k sets (needs Node on
    the box).
  These were run on the laptop; on the box they're free hours.

## Phase 4: wrap-up (≈ 22:30–24:00)

- Round robin among about 6 checkpoints spread over the run (and
  `random`), 1,024 battles a pair, both seats. Wins should rise with
  training time. A non-monotone table is a finding.
- Pull every checkpoint, `log.jsonl`, `teams*.npz` and the checker
  outputs. Check the files open on the laptop before destroying the
  instance.
- Write the measurements into `nn/sizing/SIZES.md`, and the outcome of Phase 2
  and the main run into CLAUDE.md's "Training" status.

## If time runs short

Drop in this order: the CPU checkers, the restarts with new anchors, run
C, the round robin. Never drop Phase 1's memory and speed numbers or
the final sync.

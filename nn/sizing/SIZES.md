# Network sizes and estimated 4090 inference time

Every time below "Measured" is **estimated, not measured**.
`~/.venv/bin/python nn/sizing/estimate_4090.py` regenerates every number. Replace
them with measurements as they come.

## Measured on the 4090 (2026-10-25 and 10-26)

The estimates below were optimistic for the actor. Measured:

| | HistoryNet (21.2M) | cs, the causal net (4.68M) |
|---|---:|---:|
| Env (16 threads) | 2.48M decisions/s | 0.58M on 8 threads with state tokens (1.38M without) |
| Actor | 9–14k eager; ~26k compiled + grouped, plateau at 4096 battles | 78k eager, 130k CUDA-graphed at 8192 battles (135k at 16384) |
| Learner, ~150k decisions | 8.19 s (7.7 GB) | 2.43 s (16.4 GB) bench; 4.2–6.0 s in the loop |

Also benched (2026-10-26, same data): S1, a HistoryNet shrunk to 4.78M,
6.34 s learner; R, a GRU over summaries (d 192 or 256), 2.40–3.46 s
learner and up to 104k decisions/s eager actor. The HistoryNet's
microbatch: 256 is 8.5 GB, 512 is 14.8 GB, 1024 runs out of memory (full
history). bf16 against fp32 log-prob gap: 1.3e-2.

## Summary (2026-10-23, estimates)

The chosen net is the **HistoryNet** (the user's, 2026-10-23). Its two
encoders attend both ways.

At B = 256, mean 20 summaries, `raw_latest` on:

| Net | Params | GFLOP/decision | Decisions/s, bf16 |
|---|---:|---:|---:|
| **HistoryNet** (chosen) | 21.23M | 1.22 | **57k** |
| Ataraxos move net (uncached, 256-token window) | 15.39M | 8.47 | 9.1k |
| Cached causal move net (set aside) | 16.08M | 0.54 | 85k |

- **Actor batch:** B = 256 decisions per forward pass, two batches in
  flight. This is about 95% of the plateau, and the plateau starts around
  B = 256 for every net here.
- **Where the bound is:** the HistoryNet's GPU side is about 40× slower than
  the CPU side. `bench_server` measured 2.4M decisions/s for hoenn, tokens
  and requests on 16 threads, with the GPU stubbed out. The bench leaves out
  Obs extraction, model features and the learner's data handling. The
  sweep below gives 2.3–4.2M on an 8-core laptop.
- **Precision:** bf16 now. fp16 with fp16 accumulate is the next step, about
  1.5×.
- **Against Ataraxos:** it trained at 21.7k steps per second per H100, all
  included: 208 billion steps on 16 H100s in a week (`docs/ataraxos.pdf`,
  pp. 15, 40). A step is one player's move, so one of our decisions. Our
  inference alone is 57k per 4090. With training added it would be lower;
  that hasn't been estimated.

A **decision** is one side's choice. A normal update takes two decisions,
and a forced switch takes one. Random self-play averages 76 decisions per
game, about 38 per side.

## How the estimate works

`nn/sizing/estimate_4090.py` uses a per-kernel roofline. Each kernel of one forward
pass takes `max(FLOPs / (peak × 0.6), bytes / (1008 GB/s × 0.8))` plus a
fixed cost per kernel: 2 µs with CUDA graphs ("graphed"), 6 µs in eager mode.
By default weights and activations are bf16, attention is fused (flash), and
variable-length sequences are packed (varlen), not padded.

- **Spec numbers, from memory and unchecked:** 1008 GB/s. Dense tensor
  throughput is 165 TFLOP/s for bf16 and fp16 with fp32 accumulate, 330 for
  fp16 with fp16 accumulate, and about 660 for fp8.
- **Assumed:** 60% of peak on GEMMs, 80% of the bandwidth, the per-kernel
  costs, torch.compile fusing the ~15 embedding gathers into a few kernels,
  and 22 GB/s pinned PCIe for the upload.
- **Measured inputs** (`tools/bench_server.cpp`, random self-play,
  2026-10-23): 5.3 log lines per update, about 38 decisions per side per
  game.
- **Small batches are optimistic.** Small GEMMs won't reach 60% of peak, so
  the B = 1 and B = 16 rows are lower bounds on time.
- **FLOPs checked:** each net's analytic FLOPs are checked against
  `FlopCounterMode` on the real module (per section below). The counter
  misses attention on CPU unless the fused path is off.

## HistoryNet (`nn/history_net.py`, chosen)

It works in three levels. The design is the user's (2026-10-23); the sizes
are Claude's:

1. **LineEncoder:** turns one log line (`src/tokens.hpp`'s Token) into one
   vector. Each field is embedded by the tables it shares with the request,
   cut to 64 by a per-slot linear, concatenated, and passed through an MLP
   (896 → 1536 → 384).
2. **UpdateEncoder:** 2 layers, d 384, attending both ways. It reads one
   update, the lines between two of a side's decisions, with their positions
   in the update. Before the lines come a **summary token**, a
   **request-kind token** (move, forceSwitch or wait) and the 11 request
   tokens of the request that ends the update, all fixed embeddings with no
   position (the user's, 2026-10-23). The summary token's output is the
   update's summary. There is one summary per update.
   Each player reads their own split log, as at test time (the user's,
   2026-10-23). The two views differ only in the HP lines and the foe's
   `[silent]` Pressure line, so a line both views share goes through the
   LineEncoder once (`summarize`'s `lines` argument). The estimate assumes
   this halves the lines embedded (`LINE_SHARE`, unmeasured).
3. **HistoryEncoder:** 8 layers, d 384, 8 heads, FF 1536, attending both
   ways. It reads the value token, the 11 request tokens (the decision
   tokens), every summary so far (positions counted back from the latest,
   at most 128), and, with `raw_latest` on, the latest update's lines
   unsummarized.
4. **Heads:** the value head gives W/L/D. The policy head dots a query from
   the active Pokémon with keys from the 4 move tokens and the 5 bench
   Pokémon.

It has 21.23M parameters: 14.2M in the HistoryEncoder, 3.5M in the
UpdateEncoder, and the rest in the LineEncoder and embeddings. Padding
doesn't change the outputs, and neither does passing shared line
embeddings (fp32, max difference 0). The analytic FLOPs matched
`FlopCounterMode` to within 0.6% before the request prefix was added
(1.132 against 1.139 GFLOP); that check hasn't been rerun since.

**Inference:** a summary depends only on its update, so it's computed once
and stored per game. A decision runs the LineEncoder and the UpdateEncoder
on its new update, then the HistoryEncoder over everything. Attending both
ways means the HistoryEncoder can't cache, so its cost grows with the game.
**Training** costs one HistoryEncoder pass per decision.

`raw_latest` on, mean 20 summaries, bf16:

| B | graphed ms | eager ms | decisions/s |
|---:|---:|---:|---:|
| 1 | 0.28 | 0.71 | 3.6k |
| 16 | 0.49 | 0.93 | 33k |
| 64 | 1.29 | 1.73 | 50k |
| 256 | 4.51 | 4.94 | 57k |
| 1024 | 17.4 | 17.8 | 59k |
| 4096 | 68.8 | 69.3 | 60k |

For `tools/bench_server.cpp`: about `GPU_MS 0.22`, `ITEM_US 17`.

**By history length and `raw_latest`** (decisions/s, graphed). 40 and 60
summaries stand for a long game's late decisions:

| summaries | raw_latest | GFLOP/decision | B = 64 | B = 256 | B = 1024 |
|---:|:---:|---:|---:|---:|---:|
| 20 | no | 1.06 | 55k | 64k | 67k |
| 20 | yes | 1.22 | 50k | 57k | 59k |
| 40 | no | 1.65 | 39k | 43k | 44k |
| 40 | yes | 1.81 | 36k | 39k | 40k |
| 60 | no | 2.25 | 30k | 32k | 33k |
| 60 | yes | 2.41 | 28k | 30k | 31k |

**By precision** (`raw_latest` on, 20 summaries, decisions/s, graphed):

| Precision | B = 64 | B = 256 | B = 1024 |
|---|---:|---:|---:|
| bf16 or fp16, fp32 accumulate | 50k | 57k | 59k |
| fp16, fp16 accumulate | 69k | 85k | 90k |
| fp8 GEMMs, bf16 activations | 72k | 92k | 99k |
| fp8 GEMMs and activations (best case) | 112k | 159k | 177k |

- **fp16 accumulate** gives about 1.5×, not 2×: once the GEMMs are fast,
  about half the time is memory traffic.
- **fp8 GEMMs alone** add little beyond that, because the net becomes
  memory-bound. The real gain needs fp8 activations too. Those rows are
  optimistic: they assume 60% of peak on small GEMMs and leave out the
  kernels that convert to and from fp8 and compute the scales.
- **How well it takes each precision:** bf16 is standard and safe. fp16
  needs LayerNorm, the softmax and the logits kept in fp32, because the
  residual stream or attention scores can pass fp16's limit of 65,504. fp8
  needs per-tensor or per-channel scales and calibration (TensorRT or
  torchao), with the embeddings, norms and heads kept higher. The inputs
  are discrete IDs and an HP fraction, so they pose no problem.
- **RL catch:** if the actors and the learner differ in precision, they
  compute different log-probabilities with the same weights, and PPO's
  ratio and KL to the data policy read that as policy drift. Either the
  learner recomputes the data policy's log-probabilities itself, or both
  run at the same precision.

## Ataraxos move net (`nn/move_net.py`, the baseline)

This is the paper's move net (Table S10): an encoder-only pre-LN
transformer with depth 8, d 384, 8 heads and FF 1536. Input: the last 256
log tokens (summed field embeddings), plus 11 request tokens and a value
token, so the sequence is 268 long. It has 15.39M parameters; the paper's
own net has 14.7M. It does a full forward pass per decision: 8.47 GFLOP. Its
GEMMs equal `FlopCounterMode`'s 7.59, and attention adds 0.88.

| B | graphed ms | eager ms | upload ms | decisions/s |
|---:|---:|---:|---:|---:|
| 1 | 0.28 | 0.61 | 0.00 | 3.6k |
| 16 | 1.92 | 2.25 | 0.01 | 8.3k |
| 64 | 7.18 | 7.51 | 0.02 | 8.9k |
| 256 | 28.2 | 28.6 | 0.09 | 9.1k |
| 1024 | 112 | 113 | 0.37 | 9.1k |
| 4096 | 449 | 449 | 1.49 | 9.1k |

For `tools/bench_server.cpp`: about `GPU_MS 0.16`, `ITEM_US 110`.

It's compute-bound from B ≈ 64, at about 77 TFLOP/s achieved. It re-reads
256 tokens each decision, though a decision adds only about 5.

## Cached causal move net (`nn/sizing/cached_move_net.py`, set aside)

The move net's size, but the log is causal, so each log token goes through
the trunk once and its keys and values are cached. Per decision:

- **`extend`:** the new lines are embedded, with absolute positions from the
  game's start (a learned table of 2,048). They attend causally to the
  cached last 256 tokens and to each other. Their keys and values are then
  appended to the cache.
- **`decide`:** the value and request tokens attend to the cache and to
  each other.

It has 16.08M parameters. Running it chunk by chunk gives the same output as
one pass over the whole log (fp32, max difference 6e-7, past the window).
The cost is 0.54 GFLOP per decision (GEMMs 0.48, matching the counter;
attention 0.06), and the cache is 3.15 MB per side per game.

| B | graphed ms | eager ms | decisions/s |
|---:|---:|---:|---:|
| 1 | 0.23 | 0.59 | 4.4k |
| 16 | 0.36 | 0.72 | 44k |
| 64 | 0.89 | 1.26 | 72k |
| 256 | 3.03 | 3.39 | 85k |
| 1024 | 11.6 | 11.9 | 89k |
| 4096 | 45.7 | 46.1 | 90k |

For `tools/bench_server.cpp`: about `GPU_MS 0.18`, `ITEM_US 11`.

**Why it was set aside** (2026-10-23): the user chose attention both ways,
because in a causal net a past token's representation can't be revised by
later events. Causal's advantages are mostly speed:
- one training pass per game instead of one per decision;
- inference that stays flat as the game grows;
- next-line prediction comes naturally.

When weights change, every live game's cache has to be rebuilt.

**Middle ground for later:** make the HistoryEncoder causal over summaries
and cache them, with the LineEncoder and UpdateEncoder still attending both
ways. A decision would run about 18 rows and read only 20–60 cached
summaries, likely faster than 85k. That hasn't been estimated.

## bench_server sweep (2026-10-23)

Raw lines in `nn/sizing/sweep_raw.txt`. Ryzen 7 5825U laptop (8 cores, 16
threads), on AC with the `performance` governor. 7 s per run, seeds 1 and 2.
Hoenn runs as `Options<FixedLog, NullChance, NullCalc>`: the log is written,
chance and calc are off. It covers pools 1, 2 and 4 on 8 and 16 threads, and
a queue with 8 and 16 workers whose minimum batch is 1× or 4× the battle
count, with a 500 µs timeout.

**GPU modelled** (`GPU_MS 0.22`, `ITEM_US 17`, one 4090's HistoryNet
estimate): 50–60k decisions/s in every setting, with the GPU 93–100% busy.
The 17 µs per decision alone caps it at about 59k/s.

**GPU stubbed out** (the CPU ceiling), decisions/s:

| Battles | Pools, 8 threads | Pools, 16 threads | Queue, 8 workers | Queue, 16 workers |
|---:|---|---|---|---|
| 1024 | 2.8–3.9M | 0.6–2.6M | 2.4–3.8M | 1.5–4.2M |
| 4096 | 1.2–3.1M | 1.3–2.6M | 3.3–3.8M | 2.2–3.9M |
| 16384 | 2.3–2.6M | 2.5–2.7M | 2.7–2.9M | 3.3–3.5M |

- The noise is about ±30%: the same pools setting at 4096 battles gave 1.16M
  and 2.77M on the two seeds.
- 16 threads (SMT) often loses at 1024 battles, with 4 pools down to 0.6M,
  probably from too few battles per thread (unchecked).
- The CPU side is 40–70× faster than one 4090, so the GPU is the bound.

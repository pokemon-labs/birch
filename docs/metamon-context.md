# Metamon: reference notes

Notes on Metamon (arXiv 2504.04395v2, Grigsby, Xie, Sasek, Zheng, Zhu; UT Austin; RLJ 2025,
"Human-Level Competitive Pokémon via Scalable Offline RL with Transformers"). Code is at
github.com/UT-Austin-RPL/metamon and data/checkpoints at metamon.tech. Section, figure and
table numbers below refer to the paper. Anything marked *(ours)* is a project note, not
something from the paper.

## One-paragraph summary

Metamon rebuilds each player's partially observed view from spectator-view Pokémon Showdown
(PS) replays. That turns 10+ years of human battles into an offline RL dataset. It then trains
model-free Transformer actor-critics (no search, no dynamics model, no explicit opponent model)
that adapt within a battle purely from context, the "black-box meta-RL" framing. The loss is
filtered-BC-style offline RL. The biggest gains came from adding millions of *deliberately
unrealistic* self-play trajectories (diverse "Variety Set" teams). The best model (SynRL-V2,
200M params) reaches roughly the top 10% of the ladder in Gen1–4 OU, draws Foul Play in Gen 3/4
and beats it in Gen 1/2.

## Scope and setting

- Gens 1–4, four tiers each (OU, UU, RU/UBers-ish, NU; evals focus on OU). One model plays 16
  rulesets at once, with the format given as a text token (e.g. `<gen3ou>`).
- Gens 1–4 are chosen because they have **no team preview**, the most partial observability.
- Gen 3 specifics in the paper: long battles, very popular, competitively balanced, with a
  **narrow GXE gap between median and top players** (Fig 2). That makes the top harder to
  separate from the middle.
- PS metrics: ELO (noisy, matchmaking), **Glicko-1** (better skill estimate), and **GXE**
  (estimated P(win) vs. a random opponent, corrected for matchmaking). Top humans have
  74–90% GXE. The paper recommends Glicko-1/GXE over ELO or rank for comparisons.

## Dataset: replay reconstruction (§3, App. D)

Pipeline steps:
1. Simulate the battle from the spectator log.
2. Accumulate revealed info into a running estimate of each *initial* team.
3. At the end, infer still-unrevealed info (moves, items, abilities, unseen mons) from PS
   usage stats plus revealed teams from similar replays.
4. Backfill the inferred team through the trajectory for the chosen POV player (accounting
   for roster changes). The POV player gets their inferred full team; the opponent stays at
   spectator-level info.
5. Convert to the same representation poke-env produces online. They call this closing a
   "sim2sim" gap between their own replay parser and poke-env (Fig 15).

Each step has checks, and any trajectory that enters an ambiguous or unimplemented state is
discarded (conservatively). The paper notes this leaves "holes" where certain state/action
combinations never appear (Fig 19).

Size: **475k battles → ~950k POV trajectories, 38M timesteps**, from 2014 to a Sept 2024 cutoff.
The OU tiers dominate (~430k replays for OU vs. ~7k for NU, Fig 7). Names and chat are
anonymized. The dataset has since grown to 3.5M trajectories (with Gen 9 OU added), but the
paper's experiments use the 950k set (called "RPS 950k"). SynRL-V2 adds 50k Jan–Mar 2025 human
battles (100k trajectories → "RPS 1.05M"), many of them the authors' own ladder games.

Known data issues:
- **Inferred-team error:** an expert's action may look odd because the inferred team is wrong.
  This is a fundamental limit of spectator-view data.
- **Illegal actions** never appear in human data. Policies are told which actions are invalid
  in the observation. An invalid choice gets replaced by a random valid action (this happens
  at env level, inside the transition). Invalid-action masking was added after the paper and
  made little difference at test time. Valid-action rates: 97–99% vs. heuristics and 95–98% vs.
  humans, with misses clustered in already-lost positions or at observation limits (mostly PP).
- **Unrevealed actions:** some turns have a hidden choice with no visible effect (e.g. asleep,
  fully paralyzed). These are too common to discard. BC-RNN baselines mask them. Transformer
  IL and RL *fill* them, because backing up Q through untrained steps is risky. They were
  first filled with an early small BC-RNN, later with the better BaseRNN ("Filled Actions").
  Filled labels **substantially improved Small IL** (to between Large IL and RL) but had no
  measurable effect on RL. The authors' interpretation: the original data was like a D4RL
  benchmark where good demonstrations are diluted with bad ones. SynRL-V1+SP, V1++ and V2 use
  the improved labels. Missing-action masking was later added to the RL pipeline, with
  similar results.
- **PP** is tracked during reconstruction (to discard bad replays) but **excluded from
  observations** because replay PP counts are unreliable. This came back to bite them: PP
  stall losses are the final models' most noticeable flaw.

## Formulation (§4)

- The opponent's policy π_o and team c_o are latent environment variables (Bayes-adaptive or
  meta-RL view). The objective is the expected return over p(π_o, c_o) and p(c_p) (eq. 1).
  The offline data stands in for that distribution, assuming history ≈ the current
  metagame ("false, but maybe close enough" in early-gen OU).
- **Black-box context-based:** a sequence model reads the whole battle τ_{0:t} (obs, prev action,
  prev reward) and outputs h_t to the actor and critic, trained end-to-end. No explicit
  prediction of c_o or π_o, and no dynamics model. Exploration vs. exploitation (revealing info)
  is implicit at test time.
- Footnote: a natural extension is conditioning on previous battles against the same
  opponent (Bo3).
- Rewards go into the input because they help infer what happened last turn.
- Rationale for self-play data: either match the real team and opponent distribution (hard),
  or make it **unambiguously OOD** (e.g. a rare lead), so that on a real battle the model's
  implicit p(π_o, c_o | τ_{0:i}) is unchanged early on.

## Actor loss (eq. 2, Table 1)

```
L_actor = E_τ~D [ (1/T) Σ_t  −w(h_t,a_t)·log π(a_t|h_t)  −  λ·E_{a~π}[Q(h_t,a)] ]
A(h,a) = Q(h,a) − E_{a'~π} Q(h,a')     (V ≈ mean over critic ensemble)
```

| Name | w(h,a) | λ |
|---|---|---|
| IL | 1 | 0 |
| Exp ("RL") | exp(β·A), clipped (AWAC-style). Default β=0.5, clip [1e-5, 50] | 0 |
| Exp Extreme | β=1, clip [−1e-5, 100] (sensitivity test) | 0 |
| Binary | 1[A > 0] (CRR-style) | 0 |
| Binary+MaxQ | 1[A > 0] | 1 (Small/Medium/Large), **10** for SynRL-V0/V1/V1+SP/V1++ |
| SynRL-V2 | Binary, with a **two-hot classification critic** (96 bins evenly spaced in [−110, 110]) | 0 |

- The critic uses standard 1-step TD. AMAGO is the implementation (Grigsby et al. 2024a, and
  AMAGO-2 2024b for two-hot).
- **Multi-γ:** actor and critic heads train for several γ in parallel (0.1, 0.9, 0.99, 0.999).
  Longer horizons win more (Fig 8). All evals use **γ = 0.999**.
- Finding: **every RL variant beats IL, with little difference among RL variants.** Model
  size scales cleanly for BC loss (Fig 24) but less clearly for RL.
- The two-hot critic made the binary filter **much more pessimistic** (Fig 25: % of dataset
  actions approved for BC is lower for V2 than for V1++ or Small-RL-Binary). That is seen as
  good, because most data is beginner or intermediate play.

## Observation / action / reward (§4, App. E)

- **Obs = 87 text tokens + 48 numerical features**, plus previous action (one-hot) and previous
  reward. The text is semi-readable, in a fixed order (Fig 5):
  `<format> <anychoice|...> <player> {active: name item ability type1 type2 effect status}
  4×(<move> name type category)  5×(<switch> name item ability <moveset> m1 m2 m3 m4)
  <opponent> {opp active: name item ability types effect status} <conditions> weather
  player-side-conds opp-side-conds <player_prev> move <opp_prev> move`.
  Unknowns are written as `unknownitem` / `unknownability`, and fainted slots as `<blank>`.
  Switch and move lists are in **consistent alphabetical order**, so action indices map
  predictably.
- Numerical: move base power and accuracy, HP, stats, boosts, etc. (full spec in the code).
- **Only the opponent's active Pokémon is observed.** Everything else about the opponent's
  team comes from memory. Deliberate choice: lower dimension and less distribution shift as
  the team gets revealed. It works: e.g. Sleep Clause is followed well purely from memory.
- Tokenizer uses the dataset vocab with `<unknown>`. "Aug" sets tokens to `<unknown>` at random
  per timestep to force recall from memory. It is the default for >100M models, and no
  measured effect.
- **Actions: 9 discrete.** 0–3 are active moves, 4–8 switch to team slots.
- **Reward:** `R = r_hp + 0.5·r_stat + r_faint + 100·r_win` (exact form: health net diff of
  actives scaled 0–1, status net gain on field, faints made minus faints taken, win ±1). It is
  dominated by W/L. Side effect: agents cling to life in lost positions (spam recovery) and
  never forfeit. The Large-RL critic is calibrated well enough to auto-forfeit (Fig 31).

## Architecture and hyperparameters (Fig 4, Table 3)

Per-turn **Turn Encoder** (a Transformer over text tokens + numerical tokens, with summary
tokens à la BERT CLS) → sequence of turn embeddings → **causal Transformer** → actor and
critic MLP heads.

| | Small (15M) | Medium (50M) | Large (200M) |
|---|---|---|---|
| Batch size (sequences) | 32 | 40 | 48 (96 for Synthetic) |
| Actor/critic hidden dim (2 layers, LeakyReLU) | 300 | 400 | 512 |
| Turn enc token dim / layers / summary toks / heads | 100/3/4/5 | 100/3/6/5 | 160/5/11/8 |
| Turn enc numerical tokens | 6 | 6 | 6 |
| Causal TF layers / heads | 3/8 | 6/8 | 9/20 |
| Causal TF d_model / FF | 512/2048 | 768/3072 | 1280/5120 |
| Max context (turns) | 200 | 200 | 128 |

Shared settings: LR 1e-4, 1000-step linear warmup, target critic τ = 0.004, TD loss coeff 10,
grad clip 1.5, L2 1e-4, PopArt, **critic ensemble of 4** (REDQ-style), NormFormer, σReparam,
LayerNorm, LeakyReLU.

Compute: **a single 8× A5000 node, ≥1M gradient steps** per model. An "epoch" is 25k steps,
with a checkpoint every 2 epochs. The default is epoch 40 (1M steps). V1+SP fine-tunes epochs
40→48, and V2 uses epoch 48 (still improving at 1.2M steps, cut off for time).

Early BC-RNN work (App. F.1): GRU trajectory models of 500k–4M params **underfit** the data
(Fig 26), which motivated the 15M minimum. BaseRNN (3.5M, GRU + turn encoder) is a CPU-only
opponent and the action-label filler. Tuning used top-2 accuracy (labels are high-entropy,
~70–75% top-2). WinsOnlyRNN (imitating only the winner's POV) was an ablation that didn't help.

## Evaluation setup (§5)

Team sets used to "prompt" the agent at eval time:
1. **Variety Set:** 1k procedurally generated, intentionally diverse teams per gen/tier.
   Used for OOD eval and synthetic self-play.
2. **Replay Set:** approximates top players' teams from replays (with inferred details).
3. **Competitive Set:** 10–20 complete sample teams per gen/tier from forums.

Heuristic opponents (App. C): RandomBaseline, Gen1BossAI, Grunt (greedy max damage, 1-ply),
GymLeader (Grunt + HP/boost/heal logic), PokeEnv SimpleHeuristicsPlayer, and EmeraldKaizo
(a re-implementation of the hardest Emerald ROM-hack AI). There are more in the round-robin
(BasicSwitch, BugCatcher, EKRisky, Gen1AI, KaizoPlus, MaxBP). The **Heuristic Composite
Score** is the average win rate vs. 6 of them on the Variety Set. RL saturates it in OU
(<250k steps). Heuristic performance drops from OU to NU, following data volume.

The PokeEnv heuristic does poorly vs. humans in early-gen OU (Gen3OU 16–54, GXE ~22–27%),
worse than in randoms. Humans called it a bot because of a lack of move diversity and
multi-turn plans.

## Model progression (Table 4)

| Model | Data | Loss | Notes |
|---|---|---|---|
| Small/Med/Large IL | RPS 950k | BC | |
| Small/Med/Large RL | RPS 950k | Exp w | Large-RL ≈ intermediate human |
| *-RL (Binary+MaxQ) | RPS 950k | Binary, λ=1 | |
| SynRL-V0 | +1M Gen1 & Gen3 Variety-Set model-vs-model (ad-hoc mix of all prior policies) = 2M | Binary+MaxQ λ=10 | from scratch. 85% vs BaseRNN in Gen3OU |
| SynRL-V1 | V0 + 1M Gen2 & Gen4 = 3M | same | from scratch, consistent gains |
| SynRL-V1+SP | V1 + 2M **realistic (Replay Set) self-play** of V1 = 5M | same | fine-tuned 200k steps. Much better vs itself, *inconsistent vs humans*: "the model believes it is playing SynRL-V1" |
| SynRL-V1++ | V1 + 2M more Variety-Set model-vs-model (unrealistic teams, IL opponents) = 5M | same | fine-tuned from V1 |
| **SynRL-V2** | V1++ data + 50k new human battles (5M total) | **Binary w + two-hot critic** | from scratch. Best on every metric |

Table 5: V1+SP fine-tuned vs. V1 (at 1.2M steps) wins 59–64%, while V1 just trained longer wins
~48–54%. So the gain is from the data, not extra steps.

Fig 13 (memory): win rate vs. a full-context copy of itself rises with context length. Short
context hurts.

## Results

**vs. Foul Play** (Mariglia; custom-sim heuristic search with usage-stat team inference;
early-gen support since Jan 2025; poke-engine v0.31.0; both MCTS and expectiminimax tested;
300 battles/gen, Replay Set): the best models **draw in Gen 3 & 4** ("where effective search
depth would be lowest", i.e. where search does relatively best) and win in Gen 1 & 2 (long
horizons).

**vs. PokéLLMon** (GPT-4o, 75 battles/gen, Competitive Set): SynRL-V2 wins ~69–74 of 75 per
gen. Even Small RL wins 44–61 of 75.

**Human ladder** (late Dec 2024 to late Mar 2025, 4–8-day stints, ≥400 battles each, rotating
gens, timer always requested, random delay added to hide inference speed):
- Large-RL: intermediate, favored vs. a random opponent in Gen 1/2.
- SynRL-V2: ~top decile in all gens. Ladder percentiles (Fig 14): Gen1 95.8%, Gen2 90.9%,
  Gen3 ~90.1%, Gen4 ~88.7% (my reading of the figure layout; Gen3/Gen4 labels may be
  swapped). Gen3OU had **8,944** known active players with valid GXE.
- Peaks: V1 #46 and V2 #31 in Gen1OU. V2 was twice in the top 300 in Gen3OU. All RL models
  were in the top 500 in Gen2OU. V2 Gen1OU peak GXE was 79.9% (Glicko 1761±35) before
  tournament-alt deflation.
- Abstract: the largest replay-only RL policy has a 41–58% GXE-implied win chance, and the
  synthetic-data models 64–80%.
- Gen3OU W-L records (Table 7): Small IL 25–50, Large RL 68–67, V0 61–52, V1 82–74,
  V1+SP 80–71, V1++ 48–32, V2 76–53.
- Usernames: SmallSparks (Small-IL), DittoIsAllYouNeed (Large-IL), Montezuma2600 (Large-RL),
  Metamon1 (V0), TheDeadlyTriad (V1), ABitterLesson (V1+SP), QPrime (V1++), MetamonII (V2).
  Plus NotableWalrus and PsyduckIsUbers for misc tests. Replays can be searched by username.

Qualitative: human-like play (sensible leads, safe switches, reads). Failure modes: compounding
errors in long battles, especially vs. rare teams or strategies. **PP stalling** (the leading
cause of invalid actions; V2 handles it somewhat). Clinging to life in lost positions.

## Prior CPS AI (App. A), for reference

- **Search:** Technical Machine (Stone 2010, usage-stat inference → perfect-info
  depth-limited search). Sarantinos 2023 (#33 in Gen7 Randbats). **Foul Play** is the
  strongest open-source engine.
- **RL:** Huang & Lee 2019 (PPO self-play, 72% GXE, Gen7 Randbats). Wang 2024 (PPO + test-time
  MCTS, 79.5% GXE, 1756 Glicko, Gen4 Randbats).
- **LLM:** PokéLLMon (Hu 2024). PokéChamp (Karten 2025, LLM + minimax, concurrent work, would
  need non-trivial changes for early gens).
- The tooling is all poke-env (Sahovic 2020). Metamon ships a custom early-gen poke-env plus
  baselines, team sets, a BC template and AMAGO integration.

## Relevance to this project *(ours)*

- Gen3OU is exactly where no-search Metamon only **ties** Foul Play. That leaves room for an
  Ataraxos-style regularized self-play + test-time search + belief net to show a gain.
- Metamon's dataset, team sets, heuristic suite and checkpoints (MetamonII etc.) are ready-made
  for BC init, opponent pools and eval baselines. Watch the data issues above (filled hidden
  actions, inferred teams, no PP).
- Metamon puts all opponent-team inference into the policy's memory. An explicit belief model
  (Ataraxos-style) is the main architectural contrast.
- Lessons to carry over: include PP in the observation. Unrealistic/diverse team self-play
  beat realistic self-play for human-facing strength. Two-hot / classification critics
  helped. Use GXE/Glicko for ladder evals.

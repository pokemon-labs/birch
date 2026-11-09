"""Ataraxos self-play training (draft, 2026-10-23) over birch.env.

    ~/oak/.venv/bin/python -m birch.rl.train --run runs/x [--key value ...] TEAM_FILE ...

The recipe is ~/stratego's pyengine/core/rl.py (docs/ataraxos-context.md):
clipped PPO, a reverse KL to the data policy, an annealed reverse KL to a
magnet, terminal rewards, separate lambdas for returns and advantages, the
advantage filter, one epoch, an EMA of the weights. The differences:
  - the data's (python/rl/buffer.py): an iteration plays until `games_per_iter`
    games end, and a minibatch is whole trajectories, since a decision's
    input is its player's game so far;
  - the setup network is Exp3 over the team pool (python/rl/teams.py; the user's,
    2026-10-23), its draws counted as the Nash estimate;
  - a game ended by the turn cap (`max_turns`, 300 turns) goes by
    `at_cap` (the user's, 2026-10-26): "draw" (the default) is the tie the
    env reports, in the trajectories and Exp3; "drop" (the rule from
    2026-10-25 to 10-26, at 200) keeps no trajectory and no Exp3 round;
    "bootstrap" keeps the trajectories, each ending on its last decision's
    own value, and gives no Exp3 round;
  - the LR and magnet schedules count trained decisions, one step per
    `schedule_decisions` (5M, about one of the paper's iterations), where
    stratego's code counts iterations (Claude's, 2026-10-25), so a change of
    `games_per_iter` doesn't change how fast they anneal; 0 counts
    iterations as stratego does;
  - evaluation plays both the EMA and the current weights against each
    anchor (python/eval/agents.py: "random", "maxdamage" or a checkpoint),
    the anchor on the target's teams in the exploiter run;
  - with `target` (the exploiter run, 2026-10-30), the learner plays a
    frozen checkpoint instead of itself, P1 in the even battles and P2 in
    the odd ones, and trains on its own side only. Each side draws from its
    own pool through the env's two team distributions: the learner's is
    Exp3 over the team files, one round a game; the target's is fixed, its
    softmax over `target_teams` from `target_team_npz`'s log_w (uniform
    without one) mixed with `target_team_gamma` of uniform. Several
    targets (2026-11-07): target i plays the battle pairs 2j, 2j + 1 with
    j = i mod n, so each gets an equal share of the games, with its own
    actor (any checkpoint; sizes may differ) and its own fixed distribution
    over the one shared `target_teams` pool (one `target_team_npz` each, or
    one for all); the learner keeps one Exp3, scored against all targets
    together, and exploit/score_i is the score against target i. `init` starts
    from a checkpoint's weights, EMA and optimizer, at iteration 0 with no
    trained decisions (the schedules start over; the user's, 2026-10-30). teams{it}.npz is the learner's
    Exp3, its pairs (learner team, target team) from the learner's side,
    and the target's draw counts;
  - with `uniform_coef` (2026-11-09, the user's: the release net plays
    only its own teams), every gradient step also pushes the net toward
    uniform on unlicensed teams: KL(uniform || policy) over the legal
    choices and KL(uniform || value) toward (1/3, 1/3, 1/3), times
    `uniform_coef`, on positions from a side env. Licensed means the
    learner's pool (`teams`), by what the net sees of its own team in its
    first request (drm.py's `signature`: slot order and gender don't count,
    so a reordered licensed team is licensed). The side env plays
    `uniform_battles` battles on `uniform_teams` (near misses of the
    licensed teams, corpus teams and their near misses: drm_teams.py), plus
    `uniform_random_battles` on truly random teams; each seat's game is
    played by the learner's current net, or uniform random with
    `uniform_random`; the weight ramps up (`uniform_coef_start`,
    `uniform_ramp`, held by `uniform_hold_below`); both seats are trained, except trajectories whose
    team is licensed by signature. Each iteration plays `uniform_games`
    games there after the main ones; their trajectories are split over the
    PPO minibatches, one share a step, so the two losses share each step
    (and its gradient clip). Logged as uniform/*: the KLs and the
    normalized entropies per category (perturbed = a uniform_teams file
    named *perturbed*, corpus = the other files, random);
  - the net is the small causal net (python/nn/causal.py, 2026-10-26; `size`
    cs, cs2 or cs_tiny): the env adds the bookkeeping state, the actor
    caches each layer's keys and values (python/nn/causal.py's CausalActor, CUDA-graphed
    with `graphs`), and the value is W/D/L logits by cross-entropy against
    TD(lambda) over the distribution. The HistoryNet (run D) was removed
    2026-10-30.

Every Config field is a flag (`--gae_lambda 0.5`); a list takes several
comma-separated values (`--anchors random,runs/a/ckpt100.pt`), so the
team files can follow as positional arguments. The run directory gets
config.json (the flags, and under "code" the birch and hoenn commits),
log.jsonl (one line per iteration), ckpt{it}.pt and, with a
pool, teams{it}.npz (Exp3's log-weights, p and q_avg, the draw counts, the names,
and every ordered team pair's wins, ties, losses and capped ties so far from
P1's side, as pair_a, pair_b, pair_wdlc; `python/eval/pairs.py` prints them).
On CUDA, gpu.csv samples nvidia-smi (`--gpu_log` seconds); log.jsonl's
`time` lines it up with the phases. The diagnostics are python/rl/metrics.py's.

`--resume latest` (the run's newest checkpoint) or `--resume PATH` carries on
from a checkpoint: weights, EMA, optimizer, iteration, Exp3, the draw counts
and the RNGs. The games in progress at the save are dropped (the user's,
2026-10-23), and the env restarts from a seed drawn from (seed, iteration).
The flags are this invocation's, so anchors or eval settings can change; the
net's size can't. Each resume writes config_resume{it}.json, and log.jsonl
gets a {"resume": it} line, after which a resumed iteration's line replaces
any earlier one with the same `it`.
"""

import argparse
import atexit
import dataclasses
import json
import math
import os
import re
import resource
import shutil
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np
import torch

import birch.env
from birch.nn import CHOICES
from birch.nn.causal import SIZES, CausalPolicy, DeviceData, learner_forward, make_actor, make_net
from birch.eval.agents import NetAgent, load_policy, make_agent, match, subset
from birch.rl.buffer import Buffer, minibatches, returns_and_advantages, split
from birch.rl import metrics
from birch.rl import teams

@dataclass
class Config:
    run: str = "runs/default"
    teams: list = field(default_factory=list)  # team files; none: truly random teams
    size: str = "cs"
    # env
    battles: int = 1024
    threads: int = 8
    seed: int = 1
    # the turn cap, in turns, and what a capped game counts as: "draw",
    # "drop" or "bootstrap" (the user's, 2026-10-26: 300 and a draw; 200 and
    # dropped before)
    max_turns: int = 300
    at_cap: str = "draw"
    # Exp3 over the team pool (python/rl/teams.py): uniform exploration gamma_t =
    # max(floor, gamma (1 + rounds / tau)^-decay), rounds two per game, about
    # 0.04 at 16M rounds (a 24 h rental; the user's, 2026-10-25), tau 0 fixed;
    # the step size (0: gamma_t / pool size)
    team_gamma: float = 0.1
    team_gamma_floor: float = 0.01
    team_gamma_tau: float = 3e6
    team_gamma_decay: float = 0.5
    team_eta: float = 0.0
    # the exploiter run (see the top): the frozen opponents, checkpoints or
    # policy files (config and weights), and which of their weights; their
    # shared pool, their log-weights over that pool (teams{it}.npz files or
    # checkpoints' Exp3: one per target, or one for all) and the uniform
    # mixed in
    target: list = field(default_factory=list)
    target_weights: str = "ema"
    target_teams: list = field(default_factory=list)
    target_team_npz: list = field(default_factory=list)
    target_team_gamma: float = 0.05
    # start from this checkpoint (not a resume: iteration 0, Exp3 fresh)
    init: str = ""
    # the uniform term on unlicensed teams (see the top); 0 off
    uniform_coef: float = 0.0
    # its ramp (2026-11-09: a fixed 1 flattened the licensed play in 2
    # iterations): from uniform_coef_start up by (uniform_coef - start) /
    # uniform_ramp an iteration to uniform_coef, held (not raised) while the
    # mean exploit/score of the last 5 iterations is under
    # uniform_hold_below (0: never held); uniform_ramp 0: uniform_coef at once
    uniform_coef_start: float = 0.0
    uniform_ramp: int = 0
    uniform_hold_below: float = 0.0
    uniform_teams: list = field(default_factory=list)
    uniform_battles: int = 1024
    uniform_random_battles: int = 256
    uniform_games: int = 1024
    uniform_random: float = 0.5
    # iteration
    iters: int = 10**9
    # the user's, 2026-10-25: ~6k kept decisions a step, as the paper's 16
    # GPUs; ~50 steps an iteration (est.)
    games_per_iter: int = 16384
    minibatch: int = 6144  # kept decisions per gradient step
    # kept decisions per forward/backward pass, the gradients accumulated over a
    # minibatch's passes (the user's go-ahead, 2026-10-24); 0: one pass
    microbatch: int = 0
    # Ataraxos (stratego's RLConfig defaults)
    clip_range: float = 0.2
    td_lambda: float = 0.8
    gae_lambda: float = 0.5
    vf_coef: float = 1.0
    policy_coef: float = 1.0
    kl_coef: float = 0.1
    temperature_coef: float = 0.05
    temperature_decay: float = 0.3
    temperature_ceil: float = 0.1
    temperature_floor: float = 0.005  # stratego's 0.001; Claude's, 2026-10-25
    lr_coef: float = 0.5
    lr_decay: float = 1.1
    lr_ceil: float = 1e-4
    lr_floor: float = 5e-6
    # trained decisions per schedule step (0: one per iteration, as stratego)
    schedule_decisions: float = 5e6
    weight_decay: float = 0.0
    max_grad_norm: float = 0.267
    adv_filt_rate: float = 0.75
    adv_filt_thresh: float = 0.01
    # per iteration: stratego's 0.999 over 42k iterations; 0.99 averages the
    # last ~100 of a run of hundreds (the user's, 2026-10-25)
    ema_decay: float = 0.99
    # "attack_switch": half on moves, half on switches, uniform within (the
    # default, 2026-10-23); "uniform": uniform over the legal choices
    magnet: str = "attack_switch"
    # evaluation (python/eval/agents.py): "random", "maxdamage" or checkpoint paths;
    # every ~15 min and saves every ~30 min at ~125 s an iteration (est.)
    anchors: list = field(default_factory=lambda: ["random", "maxdamage"])
    eval_every: int = 7
    eval_battles: int = 512
    save_every: int = 15
    resume: str = ""  # "latest" or a checkpoint path
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    compile: bool = False  # torch.compile the net's summarize, history and decision block (compile_net)
    amp: bool = True  # bf16 autocast on CUDA, actor and learner
    # the causal net's actor as CUDA graphs over fixed shapes (CUDA only;
    # 130k against 78k decisions/s eager at 8192 battles, 2026-10-26)
    graphs: bool = True
    # seconds between nvidia-smi samples into the run's gpu.csv (utilization,
    # memory, power, clocks), to read against log.jsonl's phase times; 0: off
    gpu_log: float = 2.0


def power_schedule(coef, step, decay, ceil, floor):
    return min(max(coef / (step + 1) ** decay, floor), ceil)


def magnet(choices: torch.Tensor, legal: torch.Tensor, kind: str) -> torch.Tensor:
    """The magnet's log-probs [B, CHOICES] (-inf off the legal ones)."""
    legal_f = legal.float()
    if kind == "uniform":
        p = legal_f / legal_f.sum(-1, keepdim=True)
    elif kind == "attack_switch":
        move = ((choices & 3) == 1) & legal
        swap = legal & ~move
        nm, ns = move.sum(-1, keepdim=True), swap.sum(-1, keepdim=True)
        groups = (nm > 0).float() + (ns > 0).float()
        p = (move.float() / nm.clamp(min=1) + swap.float() / ns.clamp(min=1)) / groups
    else:
        raise ValueError(kind)
    return torch.log(p).masked_fill(~legal, -1e9)


def compile_net(net: CausalPolicy) -> CausalPolicy:
    """Compiles `net`'s summarize, run_core and decide in place, so the
    actor, the learner and the evals all run them compiled, and the
    state_dict (and so every checkpoint) is unchanged. Shapes are dynamic:
    the batch, the lines and the history vary every call."""
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    # torch 2.11's coalescing analysis asserts on summarize's backward with
    # dynamic shapes (tiling_utils.get_pw_red_splits); a tiling heuristic only
    torch._inductor.config.triton.coalesce_tiling_analysis = False
    net.run_core = torch.compile(net.run_core, dynamic=True)
    net.decide = torch.compile(net.decide, dynamic=True)
    net.summarize = torch.compile(net.summarize, dynamic=True)
    return net


class Learner:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        self.net = make_net(SIZES[cfg.size]).to(self.dev)
        self.ema = make_net(SIZES[cfg.size]).to(self.dev).eval()
        self.ema.load_state_dict(self.net.state_dict())
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.optim = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr_ceil, weight_decay=cfg.weight_decay)
        if cfg.compile:
            compile_net(self.net)
            compile_net(self.ema)
        self.dd = None  # the DeviceData for the data being trained on
        self.udd = None  # the uniform term's
        # the uniform term's current weight (its ramp; saved in checkpoints)
        self.ucoef = cfg.uniform_coef_start if cfg.uniform_ramp > 0 else cfg.uniform_coef
        self.it = 0
        self.decisions = 0  # trained, for the schedules

    def schedule_step(self):
        cfg = self.cfg
        return self.decisions / cfg.schedule_decisions if cfg.schedule_decisions > 0 else self.it

    def device_data(self, data, ret=None, adv=None):
        """The DeviceData for (data, ret, adv), built once."""
        dd = self.dd
        if dd is None or dd.src is not data or dd.ret_src is not ret or dd.adv_src is not adv:
            self.dd = dd = DeviceData(data, self.dev, ret, adv)
        return dd

    def train(self, data, rng, uniform=None):
        """One epoch of PPO over `data`; `uniform` = (Data, keep, category per
        decision) adds the uniform term's share to each step."""
        cfg, dev = self.cfg, self.dev
        stats = {}
        t0 = time.perf_counter()
        ret, adv = returns_and_advantages(data, cfg.td_lambda, cfg.gae_lambda)
        threshold = max(float(adv.abs().quantile(cfg.adv_filt_rate)) if len(adv) < 2**24 else
                        float(adv.abs()[torch.randperm(len(adv))[:2**24]].quantile(cfg.adv_filt_rate)),
                        cfg.adv_filt_thresh)
        keep = (adv.abs() >= threshold).numpy()
        step = self.schedule_step()
        lr = power_schedule(cfg.lr_coef, step, cfg.lr_decay, cfg.lr_ceil, cfg.lr_floor)
        temperature = power_schedule(cfg.temperature_coef, step, cfg.temperature_decay,
                                     cfg.temperature_ceil, cfg.temperature_floor)
        for g in self.optim.param_groups:
            g["lr"] = lr
        stats.update(lr=lr, temperature=temperature, schedule_step=step, adv_threshold=threshold,
                     decisions=len(adv), kept=int(keep.sum()))
        stats.update(metrics.data_stats(data, ret, adv))
        self.device_data(data, ret, adv)
        params = [p.detach() for p in self.net.parameters()]
        before = [p.clone() for p in params]
        sums = {}  # tensors on the device, read back once at the end
        steps = 0
        self.net.train()
        t1 = time.perf_counter()
        groups = list(minibatches(data, keep, cfg.minibatch, rng))
        u_chunks = [None] * len(groups)
        if uniform is not None:
            udata, ukeep, _ = uniform
            trajs = np.flatnonzero(np.add.reduceat(ukeep, udata.start) > 0) if len(udata.start) else np.zeros(0, int)
            if len(trajs):
                u_chunks = np.array_split(rng.permutation(trajs), len(groups))
                self.udd = DeviceData(udata, dev)
        for group, uchunk in zip(groups, u_chunks):
            out = self.step(data, split(data, group, keep, cfg.microbatch), keep, ret, adv, temperature,
                            uniform=None if uchunk is None or not len(uchunk) else (uniform, uchunk))
            for k, v in out.items():
                sums[k] = torch.maximum(sums[k], v) if k in sums and k.endswith("_max") else sums.get(k, 0.0) + v
            steps += 1
        self.it += 1
        self.decisions += len(data.n)
        with torch.no_grad():
            ema = [e for e in self.ema.parameters()]
            torch._foreach_mul_(ema, cfg.ema_decay)
            torch._foreach_add_(ema, params, alpha=1 - cfg.ema_decay)
            # the iteration's step against the weights' size
            delta = torch.stack(torch._foreach_norm(torch._foreach_sub(params, before))).double().pow(2).sum()
            norm = torch.stack(torch._foreach_norm(before)).double().pow(2).sum()
        t2 = time.perf_counter()
        keys = list(sums)
        *vals, delta, norm = torch.stack([torch.as_tensor(sums[k], device=dev).double() for k in keys]
                                         + [delta, norm]).tolist()
        self.dd = self.udd = None
        t3 = time.perf_counter()
        raw = dict(zip(keys, vals))
        for name in ("perturbed", "corpus", "random"):  # the uniform term's per-category means
            n_p, n_v = raw.pop(f"uniform/n_{name}", 0), raw.pop(f"uniform/nv_{name}", 0)
            pe, ve = raw.pop(f"uniform/policy_ent_sum_{name}", 0), raw.pop(f"uniform/value_ent_sum_{name}", 0)
            if n_v:
                stats[f"uniform/value_ent_{name}"] = ve / n_v
                stats[f"uniform/decisions_{name}"] = int(n_v)
            if n_p:
                stats[f"uniform/policy_ent_{name}"] = pe / n_p
        stats.update({k: v if k.endswith("_max") else v / max(1, steps) for k, v in raw.items()},
                     grad_steps=steps, param_norm=math.sqrt(norm), update_ratio=math.sqrt(delta / max(norm, 1e-30)),
                     # the step's CPU time before the loop, issuing it, and waiting for the GPU after it
                     train_prep_s=t1 - t0, train_issue_s=t2 - t1, train_wait_s=t3 - t2)
        return stats

    def forward(self, data, group, keep):
        """The net on trajectories `group` (causal_net.learner_forward).
        Returns (ids [K] of the kept decisions in `data`, logits [K,
        CHOICES], value logits [K, 3], choices [K, CHOICES], n [K]), the
        tensors on the device."""
        ids, _, logits, value, choices, n = learner_forward(self.net, self.device_data(data), group,
                                                            keep, self.dev, self.cfg.amp)
        return ids, logits, value, choices, n

    def step(self, data, micros, keep, ret, adv, temperature, uniform=None):
        """One optimizer step over a minibatch given as micro-batches
        (`split`), plus the uniform term on `uniform` = ((Data, keep,
        category), trajectories) when given."""
        out = self.gradients(data, micros, keep, ret, adv, temperature)
        if uniform is not None:
            out.update(self.uniform_gradients(*uniform))
        grad_norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
        self.optim.step()
        # grad_norm is before clipping; grad_clipped averages to the share of steps clipped.
        # Tensors, on the device: train reads them back once.
        return dict(out, grad_norm=grad_norm, grad_norm_max=grad_norm,
                    grad_clipped=(grad_norm > self.cfg.max_grad_norm).float())

    def gradients(self, data, micros, keep, ret, adv, temperature):
        """The minibatch's gradients in .grad, accumulated over its
        micro-batches: each pass's losses are means over its kept decisions,
        weighted by its share of them, so the sum is the mean over the
        minibatch, as one pass over it would give. Returns the stats, means
        over the minibatch's kept decisions."""
        self.optim.zero_grad(set_to_none=True)
        counts = [int(keep[np.concatenate([np.arange(s, s + l) for s, l in
                                           zip(data.start[g], data.length[g])])].sum()) for g in micros]
        total = sum(counts)
        sums = {}
        for g, k in zip(micros, counts):
            loss, out = self.loss(data, g, keep, ret, adv, temperature)
            (loss * (k / total)).backward()
            for key, v in out.items():
                sums[key] = (torch.maximum(sums[key], v) if key in sums and key.endswith("_max") else
                             v if key.endswith("_max") else sums.get(key, 0.0) + v * k / total)
        return sums

    def uniform_gradients(self, uniform, trajs):
        """The uniform term's gradients, added to .grad: uniform_coef times
        the mean over the kept decisions of trajectories `trajs` of
        KL(uniform || policy) + KL(uniform || value). Returns its stats
        (means over those decisions; per category, sums and counts, which
        train averages over the steps)."""
        cfg, dev = self.cfg, self.dev
        udata, ukeep, ucat = uniform
        micros = split(udata, trajs, ukeep, cfg.microbatch)
        counts = [int(ukeep[np.concatenate([np.arange(s, s + l) for s, l in
                                            zip(udata.start[g], udata.length[g])])].sum()) for g in micros]
        total = max(1, sum(counts))
        sums = {}
        cat_t = torch.from_numpy(ucat).to(dev)
        for g, k in zip(micros, counts):
            if not k:
                continue
            ids, idt, logits, value, _, n = learner_forward(self.net, self.udd, g, ukeep, dev, cfg.amp)
            legal = torch.arange(CHOICES, device=dev)[None] < n[:, None]
            logq = torch.log_softmax(logits.float().masked_fill(~legal, -1e9), -1)
            nf = n.float()
            kl_p = -torch.log(nf) - logq.masked_fill(~legal, 0).sum(-1) / nf
            lv = torch.log_softmax(value.float(), -1)
            kl_v = -math.log(3) - lv.mean(-1)
            loss = self.ucoef * (kl_p + kl_v).mean()
            (loss * (k / total)).backward()
            with torch.no_grad():
                p = logq.exp() * legal
                ent = -(p * logq.masked_fill(~legal, 0)).sum(-1) / torch.log(nf).clamp(min=1e-9)
                vp = lv.exp()
                vent = -(vp * lv).sum(-1) / math.log(3)
                one = n > 1  # a forced choice has no entropy to speak of
                c = cat_t[torch.as_tensor(ids, device=dev)]
                w = k / total
                sums["uniform/policy_kl"] = sums.get("uniform/policy_kl", 0.0) + kl_p.mean() * w
                sums["uniform/value_kl"] = sums.get("uniform/value_kl", 0.0) + kl_v.mean() * w
                for ci, name in ((1, "perturbed"), (2, "corpus"), (3, "random")):
                    m = (c == ci) & one
                    sums[f"uniform/n_{name}"] = sums.get(f"uniform/n_{name}", 0.0) + m.float().sum()
                    sums[f"uniform/policy_ent_sum_{name}"] = (sums.get(f"uniform/policy_ent_sum_{name}", 0.0)
                                                              + (ent * m).sum())
                    mv = c == ci
                    sums[f"uniform/value_ent_sum_{name}"] = (sums.get(f"uniform/value_ent_sum_{name}", 0.0)
                                                             + (vent * mv).sum())
                    sums[f"uniform/nv_{name}"] = sums.get(f"uniform/nv_{name}", 0.0) + mv.float().sum()
        return {k: v.detach() if torch.is_tensor(v) else torch.tensor(v, device=dev) for k, v in sums.items()}

    def loss(self, data, group, keep, ret, adv, temperature):
        cfg, dev = self.cfg, self.dev
        dd = self.device_data(data, ret, adv)
        _, idt, logits, value, choices, n = learner_forward(self.net, dd, group, keep, dev, cfg.amp)
        old, a, A, R = dd.logp[idt], dd.pick[idt][:, None], dd.adv[idt], dd.ret[idt]
        legal = torch.arange(CHOICES, device=dev)[None] < n[:, None]
        logp = torch.log_softmax(logits.float().masked_fill(~legal, -1e9), -1)
        p = logp.exp() * legal
        old = old.clamp(min=-1e9).masked_fill(~legal, -1e9)

        ratio = torch.exp(logp.gather(1, a)[:, 0] - old.gather(1, a)[:, 0])
        clipped = torch.clamp(ratio, 1 - cfg.clip_range, 1 + cfg.clip_range)
        policy_loss = -torch.min(A * ratio, A * clipped).mean()
        kl_data = (p * (logp - old)).sum(-1).mean()
        kl_magnet = (p * (logp - magnet(choices, legal, cfg.magnet))).sum(-1).mean()
        value_loss = -(R * torch.log_softmax(value.float(), -1)).sum(-1).mean()  # against the returns' W/D/L
        loss = (cfg.policy_coef * policy_loss + temperature * kl_magnet + cfg.vf_coef * value_loss
                + cfg.kl_coef * kl_data)
        ent = -(p * logp).sum(-1)
        entropy = ent.mean()
        # detached tensors, not floats: a .item() per stat was a sync per pass
        return loss, {k: v.detach() for k, v in dict(
            loss=loss, policy_loss=policy_loss, value_loss=value_loss, kl_data=kl_data, kl_magnet=kl_magnet,
            entropy=entropy, entropy_norm_learner=(ent / torch.log(n.float())).mean(),
            clip_frac=((ratio - 1).abs() > cfg.clip_range).float().mean(),
            ratio_mean=ratio.mean(), ratio_max=ratio.max()).items()}

    def save(self, path, exp3=None, rng=None, team_counts=None, pairs=None):
        """Written to a temporary file and renamed, so a sync never copies
        half a checkpoint."""
        ck = dict(net=self.net.state_dict(), ema=self.ema.state_dict(), optim=self.optim.state_dict(),
                  it=self.it, decisions=self.decisions, config=dataclasses.asdict(self.cfg),
                  exp3=exp3.state() if exp3 is not None else None,
                  rng=rng.bit_generator.state if rng is not None else None,
                  torch_rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                  team_counts=team_counts,
                  pairs=pairs.state() if pairs is not None else None, ucoef=self.ucoef)
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load(self, ck):
        if ck["config"]["size"] != self.cfg.size:
            raise ValueError(f"checkpoint is size {ck['config']['size']!r}, not {self.cfg.size!r}")
        self.net.load_state_dict(ck["net"])
        self.ema.load_state_dict(ck["ema"])
        self.optim.load_state_dict(ck["optim"])
        self.it = ck["it"]
        self.decisions = ck.get("decisions", 0)
        if ck.get("ucoef") is not None:
            self.ucoef = ck["ucoef"]

    def init_from(self, ck):
        """`init`: a checkpoint's weights, EMA and optimizer, at iteration 0
        with no trained decisions, so the schedules start at step 0. A policy
        file (config and EMA only) gives the EMA to both and a fresh optimizer."""
        if ck["config"]["size"] != self.cfg.size:
            raise ValueError(f"checkpoint is size {ck['config']['size']!r}, not {self.cfg.size!r}")
        self.net.load_state_dict(ck.get("net", ck["ema"]))
        self.ema.load_state_dict(ck["ema"])
        if "optim" in ck:
            self.optim.load_state_dict(ck["optim"])
        self.decisions = 0


def target_team_probs(path, kt, names, gamma):
    """A target's fixed team distribution over its pool of `kt` teams
    (`names`): the softmax of a teams{it}.npz's or a checkpoint's Exp3
    log-weights ("" uniform) mixed with `gamma` of uniform."""
    e = teams.Exp3(kt, gamma)  # never updated: fixed
    if path.endswith(".pt"):  # a checkpoint's Exp3: only the pool size can be checked
        log_w = torch.load(path, map_location="cpu", weights_only=False)["exp3"]["log_w"]
        if len(log_w) != kt:
            raise ValueError(f"{path}'s Exp3 has {len(log_w)} teams, --target_teams {kt}")
        e.log_w = np.asarray(log_w, np.float64).copy()
    elif path:
        z = np.load(path)
        if list(z["names"]) != names:
            raise ValueError(f"{path}'s names don't match --target_teams")
        e.log_w = np.asarray(z["log_w"], np.float64).copy()
    return e.probs()


def latest_checkpoint(run):
    its = [int(m.group(1)) for f in os.listdir(run) if (m := re.fullmatch(r"ckpt(\d+)\.pt", f))]
    if not its:
        raise FileNotFoundError(f"no ckpt*.pt in {run}")
    return os.path.join(run, f"ckpt{max(its)}.pt")


def code_version():
    """The birch and hoenn commits this process runs: each checkout's COMMIT
    file (tools/box/push.sh writes them; the box has no .git), else git, with
    "-dirty" for uncommitted changes; None if neither says. hoenn is $HOENN,
    else ~/hoenn."""
    birch = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    hoenn = os.environ.get("HOENN", os.path.expanduser("~/hoenn"))
    out = {}
    for name, d in (("birch", birch), ("hoenn", hoenn)):
        try:
            with open(os.path.join(d, "COMMIT")) as f:
                out[name] = f.read().strip()
            continue
        except OSError:
            pass
        try:
            git = lambda *a: subprocess.run(["git", "-C", d, *a], capture_output=True, text=True,
                                            check=True).stdout.strip()
            out[name] = git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
        except (OSError, subprocess.CalledProcessError):
            out[name] = None
    return out


def peak_gb(dev):
    """The device's peak allocation since the last call (CUDA only)."""
    if dev.type != "cuda":
        return None
    gb = torch.cuda.max_memory_allocated(dev) / 2**30
    torch.cuda.reset_peak_memory_stats(dev)
    return gb


def cpu_seconds():
    """This process's user + system CPU time, all threads (the env's included)."""
    t = os.times()
    return t.user + t.system


def rss_peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KiB on Linux


def start_gpu_log(cfg):
    """nvidia-smi sampling into the run's gpu.csv every cfg.gpu_log seconds,
    appended across resumes; None on CPU, without nvidia-smi, or off. It's
    stopped at a normal exit or Ctrl-C; a killed trainer leaves it running."""
    if cfg.gpu_log <= 0 or not str(cfg.device).startswith("cuda") or shutil.which("nvidia-smi") is None:
        return None
    out = open(os.path.join(cfg.run, "gpu.csv"), "a")
    proc = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,"
         "power.limit,clocks.sm,temperature.gpu", "--format=csv,nounits", f"--loop-ms={int(cfg.gpu_log * 1000)}"],
        stdout=out, stderr=subprocess.DEVNULL)
    atexit.register(proc.terminate)
    return proc


class UniformSide:
    """The uniform term's side env (see the top): the licensed signatures,
    the env over `uniform_teams` with licensed-by-signature teams weighted
    out, the random-teams env, the learner's actor for them, and a game's
    seat drawn to the net or to uniform random."""

    def __init__(self, cfg, learner, state, seed):
        from birch.eval.agents import RandomAgent
        from birch.rl import drm  # drm imports this module
        self.drm, self.cfg = drm, cfg
        if not cfg.teams or not (cfg.uniform_teams or cfg.uniform_random_battles):
            raise ValueError("uniform_coef needs the learner's teams and uniform_teams or uniform_random_battles")
        pert = [f for f in cfg.uniform_teams if "perturbed" in os.path.basename(f)]
        corpus = [f for f in cfg.uniform_teams if f not in pert]
        self.pool = drm.Pool(drm.Config(licensed=cfg.teams, perturbed=pert, corpus=corpus, seed=cfg.seed), state)
        w = np.where(np.array([s in self.pool.licensed for s in self.pool.sig]), 0.0,
                     (self.pool.kind != drm.LICENSED).astype(np.float64))
        print(f"uniform: {len(self.pool.licensed)} licensed signatures; side pool {int((w > 0).sum())} teams "
              f"({len(pert)} near-miss files, {len(corpus)} other); licensed by signature: {self.pool.collisions}")
        self.slots = []
        if w.sum() > 0 and cfg.uniform_battles:
            e = birch.env.SelfPlay(cfg.uniform_battles, seed + 104729, teams=self.pool.files, max_turns=cfg.max_turns,
                                   threads=cfg.threads, state=state)
            e.set_team_weights(w / w.sum())
            self.slots.append((e, 0))
        if cfg.uniform_random_battles:
            off = cfg.uniform_battles if self.slots else 0
            self.slots.append((birch.env.SelfPlay(cfg.uniform_random_battles, seed + 7919, teams=[],
                                                  max_turns=cfg.max_turns, threads=cfg.threads, state=state), off))
        total = (cfg.uniform_battles if w.sum() > 0 else 0) + cfg.uniform_random_battles
        self.actor = make_actor(learner.net, total, cfg.device, amp=cfg.amp, graphs=cfg.graphs)
        self.random = RandomAgent(cfg.seed + 3)
        self.bufs = [Buffer(learner.net.c.max_lines, "draw", sides=2) for _ in self.slots]
        self.obs = [e.reset() for e, _ in self.slots]
        self.game = np.full(2 * total, -1, np.int64)
        self.use_random = np.zeros(2 * total, bool)
        self.counts = {}

    def play(self, rng):
        """Plays until `uniform_games` games end; returns (Data, keep per
        decision, category per decision) for Learner.train."""
        cfg, drm = self.cfg, self.drm
        while sum(b.games() for b in self.bufs) < cfg.uniform_games:
            for j, ((env, off), buf) in enumerate(zip(self.slots, self.bufs)):
                o = self.obs[j]
                key = (o["battle"].astype(np.int64) + off) * 2 + o["player"]
                g = o["game"].astype(np.int64)
                new = self.game[key] != g
                self.game[key[new]] = g[new]
                self.use_random[key[new]] = rng.random(int(new.sum())) < cfg.uniform_random
                rnd = self.use_random[key]
                picks = np.zeros(len(o["n"]), np.uint8)
                if rnd.any():
                    picks[rnd] = self.random.act(subset(o, np.flatnonzero(rnd)))
                if (~rnd).any():
                    sub = subset(o, np.flatnonzero(~rnd))
                    sub["battle"] = (sub["battle"].astype(np.int64) + off).astype(o["battle"].dtype)
                    picks[~rnd] = self.actor.act(sub)[0]
                buf.add(o, picks, torch.zeros(len(picks), CHOICES), torch.zeros(len(picks), 3))
                self.obs[j] = env.step(picks)
                buf.end(self.obs[j])
        data = drm.concat([b.take() if b.done else None for b in self.bufs])
        cat = np.array([self.pool.category(drm.signature(data.request[s])) for s in data.start], np.int64)
        keep = np.repeat(cat != drm.LICENSED, data.length)
        self.counts = {f"uniform/traj_{c}": int((cat == i).sum()) for i, c in enumerate(drm.CATS)}
        return data, keep, np.repeat(cat, data.length)


def parse(argv) -> Config:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(Config):
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        if f.name == "teams":
            ap.add_argument("teams", nargs="*")
        elif isinstance(default, list):
            ap.add_argument(f"--{f.name}", type=lambda s: [x for x in s.split(",") if x], default=default)
        elif isinstance(default, bool):
            ap.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        else:
            ap.add_argument(f"--{f.name}", type=type(default), default=default)
    return Config(**vars(ap.parse_args(argv)))


def main(argv=None):
    cfg = parse(argv)
    os.makedirs(cfg.run, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    state = SIZES[cfg.size].state  # the net reads the bookkeeping state

    def env_factory(battles, seed=cfg.seed, teams=cfg.teams):
        return birch.env.SelfPlay(battles, seed, teams=teams, max_turns=cfg.max_turns, threads=cfg.threads,
                                  state=state)

    exploit = bool(cfg.target)
    if exploit and not (cfg.teams and cfg.target_teams):
        raise ValueError("--target needs the learner's team files and --target_teams")

    learner = Learner(cfg)
    print(f"{sum(p.numel() for p in learner.net.parameters()) / 1e6:.2f}M params on {cfg.device}")
    ck = None
    if cfg.resume:
        path = latest_checkpoint(cfg.run) if cfg.resume == "latest" else cfg.resume
        ck = torch.load(path, map_location=learner.dev, weights_only=False)
        learner.load(ck)
        if ck["rng"] is not None:
            rng.bit_generator.state = ck["rng"]
        # map_location moves these to the device; the setters want CPU tensors
        torch.set_rng_state(ck["torch_rng"].cpu())
        if ck["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        print(f"resumed from {path} at iteration {learner.it}")
    elif cfg.init:
        learner.init_from(torch.load(cfg.init, map_location=learner.dev, weights_only=False))
        print(f"initialized from {cfg.init} ({learner.decisions} trained decisions)")
    name = f"config_resume{learner.it}.json" if ck is not None else "config.json"
    with open(os.path.join(cfg.run, name), "w") as f:
        json.dump({**dataclasses.asdict(cfg), "code": code_version()}, f, indent=1)
    # a fresh run keeps the seed; a resumed one mustn't replay the first games
    env_seed = cfg.seed if ck is None else int(np.random.SeedSequence([cfg.seed, learner.it]).generate_state(1)[0])
    # the exploiter run's pool: the target's teams, then the learner's
    if exploit:
        target_names = list(env_factory(1, teams=cfg.target_teams).team_names)
        kt = len(target_names)
        env = env_factory(cfg.battles, env_seed, cfg.target_teams + cfg.teams)
        env.set_alternate(True)  # role 0, the learner's, is P1 in the even battles
    else:
        kt = 0
        env = env_factory(cfg.battles, env_seed)
    k = len(env.team_probs) - kt  # the learner's pool
    exp3 = teams.Exp3(k, cfg.team_gamma, cfg.team_eta, cfg.team_gamma_floor,
                      cfg.team_gamma_tau, cfg.team_gamma_decay) if cfg.teams else None
    if exploit:
        # target i plays battles 2j and 2j + 1 for j = i mod n, drawing from
        # env role 1 + i (src/env.hpp's set_opponents)
        nt = len(cfg.target)
        npz = cfg.target_team_npz * nt if len(cfg.target_team_npz) == 1 else cfg.target_team_npz
        if npz and len(npz) != nt:
            raise ValueError(f"{len(cfg.target_team_npz)} --target_team_npz for {nt} targets: give one per target, one, or none")
        if cfg.battles % (2 * nt):
            print(f"warning: {cfg.battles} battles don't split evenly over {nt} targets' battle pairs")
        target_probs = [target_team_probs(f, kt, target_names, cfg.target_team_gamma) for f in npz or [""] * nt]
        env.set_opponents(nt)
        for i, p in enumerate(target_probs):
            env.set_team_weights(np.r_[p, np.zeros(k)], role=1 + i)
        target_actors = []
        for i, path in enumerate(cfg.target):
            net = load_policy(path, cfg.device, cfg.target_weights)
            # each target sees only its own battles, renumbered from 0 (target_rows)
            target_actors.append(make_actor(net, 2 * -(-cfg.battles // (2 * nt)), cfg.device, amp=cfg.amp,
                                            graphs=cfg.graphs))
            print(f"exploiting target {i} {path} ({cfg.target_weights}, {type(net).__name__} "
                  f"{sum(q.numel() for q in net.parameters()) / 1e6:.2f}M): target pool {kt}, "
                  f"p_eff {np.exp(teams.entropy(target_probs[i])):.1f}")
        print(f"learner pool {k}")

    def target_rows(battle):
        """Each decision's target, and its battle in that target's own
        numbering (battle pairs 2j, 2j + 1 with j = i mod n become pair j // n)."""
        pair = battle.astype(np.int64) >> 1
        return pair % nt, (pair // nt) * 2 + (battle & 1)

    def eval_env(battles):
        """An eval's env: in the exploiter run, the learner's side draws from
        its Exp3 and the anchor's from the target's teams (the user's,
        2026-10-30), `match`'s P1 in the even battles being role 0."""
        if not exploit:
            return env_factory(battles, cfg.seed + 10**6 + learner.it)
        e = env_factory(battles, cfg.seed + 10**6 + learner.it, cfg.target_teams + cfg.teams)
        e.set_alternate(True)
        e.set_opponents(nt)  # the anchor on target i's teams in target i's battles
        e.set_team_weights(np.r_[np.zeros(kt), exp3.probs()], role=0)
        for i, p in enumerate(target_probs):
            e.set_team_weights(np.r_[p, np.zeros(k)], role=1 + i)
        return e

    def set_weights():
        if exploit:
            env.set_team_weights(np.r_[np.zeros(kt), exp3.probs()], role=0)
        else:
            env.set_team_weights(exp3.probs())

    # the env counts its own draws from zero; earlier runs' draws are added here
    counts_before = np.zeros(k, np.int64)
    if ck is not None and exp3 is not None:
        if ck["exp3"] is None or len(ck["exp3"]["log_w"]) != exp3.k:
            raise ValueError("the checkpoint's team pool doesn't match the team files")
        exp3.load(ck["exp3"])
        counts_before = np.asarray(ck["team_counts"], np.int64)
    pairs = teams.Pairs() if exp3 is not None else None
    if ck is not None and pairs is not None and ck.get("pairs") is not None:
        pairs.load(ck["pairs"])
    if exp3 is not None:
        set_weights()
    actor = make_actor(learner.net, cfg.battles, cfg.device, amp=cfg.amp, graphs=cfg.graphs)
    buffer = Buffer(learner.net.c.max_lines, cfg.at_cap, sides=1 if exploit else 2)
    side = UniformSide(cfg, learner, state, env_seed) if cfg.uniform_coef > 0 else None
    recent_scores = []

    def ended(obs):
        done = (obs["end_capped"] == 0) | (cfg.at_cap == "draw")  # a capped game counts only as a draw
        if exploit:
            # the learner's side: its seat, team (in its pool), draw probability and result
            seat = (obs["end_battle"] & 1).astype(np.int64)
            e = np.arange(len(seat))
            mine, theirs = obs["end_team"][e, seat] - kt, obs["end_team"][e, 1 - seat]
            result = np.where(seat == 0, obs["end_result"], -obs["end_result"])
            pairs.add(np.stack([mine, theirs], 1), result, obs["end_capped"])
            if done.any():
                exp3.update_rounds(mine[done], obs["end_prob"][e, seat][done], (result[done] + 1) / 2)
                set_weights()
            return
        if pairs is not None:
            pairs.add(obs["end_team"], obs["end_result"], obs["end_capped"])
        if exp3 is not None and done.any():
            exp3.update(obs["end_team"][done], obs["end_prob"][done], obs["end_result"][done])
            set_weights()

    obs = env.reset()
    ended(obs)  # a game with no decision to send can end in reset
    log = open(os.path.join(cfg.run, "log.jsonl"), "a")
    if ck is not None:
        log.write(json.dumps({"resume": learner.it}) + "\n")
        log.flush()
    anchors = {a: make_agent(a, cfg.device, cfg.seed, cfg.amp) for a in cfg.anchors}
    start_gpu_log(cfg)
    env_before = env.stats

    while learner.it < cfg.iters:
        t0 = time.perf_counter()
        cpu0 = cpu_seconds()
        peak_gb(learner.dev)
        decisions = 0
        net_s = env_s = 0.0
        learner.net.eval()
        while buffer.games() < cfg.games_per_iter:
            ta = time.perf_counter()
            if exploit:
                mine = (obs["battle"] & 1) == obs["player"]
                ours, theirs = subset(obs, np.flatnonzero(mine)), subset(obs, np.flatnonzero(~mine))
                picks = np.zeros(len(obs["n"]), np.uint8)
                if nt == 1:
                    picks[~mine] = target_actors[0].act(theirs)[0]
                else:
                    rows = np.flatnonzero(~mine)
                    which, local = target_rows(theirs["battle"])
                    for i, actor_i in enumerate(target_actors):
                        sel = np.flatnonzero(which == i)
                        if len(sel):
                            o = subset(theirs, sel)
                            o["battle"] = local[sel].astype(o["battle"].dtype)
                            picks[rows[sel]] = actor_i.act(o)[0]
                picks[mine], logp, value = actor.act(ours)
                tb = time.perf_counter()
                buffer.add(ours, picks[mine], logp, value)
                decisions += int(mine.sum())
            else:
                picks, logp, value = actor.act(obs)  # picks come back to the CPU, so the GPU work is done
                tb = time.perf_counter()
                buffer.add(obs, picks, logp, value)
                decisions += len(picks)
            tc = time.perf_counter()
            obs = env.step(picks)
            env_s += time.perf_counter() - tc
            net_s += tb - ta
            buffer.end(obs)
            ended(obs)
        t1 = time.perf_counter()
        act_gb = peak_gb(learner.dev)
        data = buffer.take()
        tu = time.perf_counter()
        uniform = side.play(rng) if side is not None else None
        uniform_s = time.perf_counter() - tu
        t1 += uniform_s  # train_s stays the learner's
        stats = learner.train(data, rng, uniform)
        if side is not None:
            stats.update(uniform_act_s=uniform_s, uniform_coef=learner.ucoef, **side.counts)
        t2 = time.perf_counter()
        train_gb = peak_gb(learner.dev)
        r = data.reward
        env_now = env.stats
        d_env = {k: env_now[k] - env_before[k] for k in env_now}
        env_before = env_now
        stats.update(it=learner.it, games=len(data.length) // buffer.sides, act_decisions=decisions,
                     decisions_per_s=decisions / (t1 - t0), act_s=t1 - t0, train_s=t2 - t1,
                     act_net_s=net_s, act_env_s=env_s, act_other_s=t1 - t0 - net_s - env_s,
                     learner_decisions_per_s=len(data.n) / (t2 - t1), learner_kept_per_s=stats["kept"] / (t2 - t1),
                     mean_length=float(data.length.mean()), ties=float((r == 0).mean()),
                     capped_rate=d_env["capped"] / max(1, d_env["games"]),
                     error_rate=d_env["errors"] / max(1, decisions),
                     forced_frac=d_env["forced"] / max(1, d_env["forced"] + decisions),
                     **{f"env_{k}": v for k, v in env_now.items()})
        if learner.dev.type == "cuda":
            stats.update(act_gb=act_gb, train_gb=train_gb)
        if exploit:
            # the learner's games against the target this iteration
            w, t, l = int((r == 1).sum()), int((r == 0).sum()), int((r == -1).sum())
            stats.update({"exploit/score": (w + t / 2) / max(1, len(r)), "exploit/wtl": [w, t, l]})
            if nt > 1:
                which = target_rows(data.battle)[0]
                for i in range(nt):
                    ri = r[which == i]
                    w, t, l = int((ri == 1).sum()), int((ri == 0).sum()), int((ri == -1).sum())
                    stats.update({f"exploit/score_{i}": (w + t / 2) / max(1, len(ri)), f"exploit/wtl_{i}": [w, t, l]})
        if side is not None and cfg.uniform_ramp > 0:  # the next iteration's weight
            recent_scores.append(stats.get("exploit/score", 1.0))
            held = (cfg.uniform_hold_below > 0 and
                    float(np.mean(recent_scores[-5:])) < cfg.uniform_hold_below)
            stats["uniform_held"] = held
            if not held:
                step = (cfg.uniform_coef - cfg.uniform_coef_start) / cfg.uniform_ramp
                learner.ucoef = min(cfg.uniform_coef, learner.ucoef + step)
        team_counts = counts_before + env.team_counts[kt:] if exp3 is not None else None
        if exp3 is not None:
            stats.update(teams.summary(exp3, team_counts))
        t3 = time.perf_counter()
        if learner.it % cfg.eval_every == 0:
            # the EMA as eval/, the current weights as eval_net/, on the same battles
            for prefix, net in (("eval", learner.ema), ("eval_net", learner.net)):
                net.eval()
                ours = NetAgent(net, cfg.device, cfg.amp)
                for name, opp in anchors.items():
                    w, t, l = match(eval_env, ours, opp, cfg.eval_battles)
                    score = (w + t / 2) / max(1, w + t + l)
                    stats[f"{prefix}/{os.path.basename(name)}"] = score
                    stats[f"{prefix}/{os.path.basename(name)}_wtl"] = [w, t, l]
                    stats[f"{prefix}/{os.path.basename(name)}_ci95"] = list(metrics.wilson(score, w + t + l))
        t4 = time.perf_counter()
        if learner.it % cfg.save_every == 0:
            learner.save(os.path.join(cfg.run, f"ckpt{learner.it}.pt"), exp3, rng, team_counts, pairs)
            if exp3 is not None:
                extra = dict(target_counts=env.team_counts[:kt], target_names=np.array(target_names)) if exploit else {}
                np.savez(os.path.join(cfg.run, f"teams{learner.it}.npz"), log_w=exp3.log_w, p=exp3.probs(), q_avg=exp3.q_avg(),
                         counts=team_counts, names=np.array(env.team_names[kt:]), **pairs.arrays(), **extra)
        t5 = time.perf_counter()
        stats.update(eval_s=t4 - t3, save_s=t5 - t4, iter_s=t5 - t0, time=time.time(),
                     games_per_s=stats["games"] / (t5 - t0), decisions_per_s_total=decisions / (t5 - t0),
                     cpu_cores=(cpu_seconds() - cpu0) / (t5 - t0), rss_peak_gb=rss_peak_gb())
        if learner.dev.type == "cuda":
            stats["eval_gb"] = peak_gb(learner.dev)
        log.write(json.dumps(stats) + "\n")
        log.flush()
        keys = ("it", "games", "games_per_s", "decisions_per_s", "act_s", "train_s", "iter_s", "act_gb", "train_gb", "loss",
                "value_loss", "value_ev", "entropy", "entropy_norm", "kl_data", "clip_frac", "grad_clipped", "kept",
                "mean_length", "ties", "exploit/score", *(f"exploit/score_{i}" for i in range(nt if exploit else 0)), "teams/gamma", "teams/p_eff", "teams/nash_eff", "teams/q_avg_eff")
        print(" ".join(f"{k}={stats[k]:.4g}" if isinstance(stats.get(k), float) else f"{k}={stats.get(k)}"
                       for k in keys if k in stats) + "".join(f" {k}={v:.3f}" for k, v in stats.items()
                                               if k.startswith("eval") and isinstance(v, float)), flush=True)


if __name__ == "__main__":
    main()

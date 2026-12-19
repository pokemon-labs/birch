"""Torch-free test-time search for birch's causal net (birch.nn.cpp.Actor)
and C++ rollouts (birch.env.Rollouts), supporting all oak search algorithms:

- `rd_mat`:   Joint Bayesian Replicator Dynamics on empirical payoff matrix
- `rd_samp`:  Sample-based EXP3-IX Bayesian Replicator Dynamics
- `mmd_team`: Joint Bayesian MMD (`per_type`)
- `mmd_pair`: Joint Bayesian MMD (`per_pair`)
- `vanilla`:  One-sided closed-form MMD (Ataraxos paper baseline)

Unlike stateless nets, birch's net has a causal history encoder (KV cache per
(battle, player) slot). At a root decision:
- Our real type (A0) copies the real actor's KV cache (which already ran on
  the root summary).
- Every other type (our alternative types A1.. and the foe's worlds B0..)
  prefills its rebuilt history summaries via `_net.act(..., decide=False)`,
  then deciding non-real types run their root decision to get both their root
  policy and post-root KV cache.
- Each search round copies the types' caches into the scheduled rollouts'
  slots and runs the rollouts in batched `_net.act` calls (Metal GPU on macOS).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np

import birch.env
from birch._ext import _net
from birch.nn import cpp

CHOICES = int(_net.CHOICES)
ALGOS = ("rd_mat", "rd_samp", "mmd_team", "mmd_pair", "vanilla")


@dataclass
class NativeSearchConfig:
    algo: str = "rd_mat"  # rd_mat | rd_samp | mmd_team | mmd_pair | vanilla
    budget: int = 512
    rounds: int = 4
    depth: int = 4
    types_a: int = 3
    types_b: int = 3
    floor: float = 0.25
    shrink: float = 1.0
    # Vanilla-only
    worlds: int = 0
    reps: int = 2
    # MMD params
    alpha: float = 0.002
    beta: float = 0.02
    foe_beta: float = -1.0
    magnet: str = "attack_switch"
    eta: float = 0.0
    extra: bool = True
    mmd_iters: int = 2000
    mmd_tol: float = 1e-5
    # RD params
    rd_iters: int = 500
    rd_lr: float = 1.0
    rd_lr_decay: float = 1.0
    ix_gamma: float = 0.05
    init_from_net: bool = True
    use_avg: bool = True
    # Action selection (temp applied before clip)
    temp: float = 1.0
    clip: float = 0.5
    rollout_temp: float = 1.0
    rollout_clip: float = 0.0
    greedy: bool = False
    act_rows: int = 512


def round_budgets(budget: int, rounds: int) -> list[int]:
    r = max(1, int(rounds))
    b = max(r, int(budget))
    base, rem = divmod(b, r)
    return [base + (1 if i < rem else 0) for i in range(r)]


def clip_policy_np(
    p: np.ndarray, legal: np.ndarray, clip: float, temp: float = 1.0
) -> np.ndarray:
    """Apply temperature `temp`, then zero legal actions with `p < clip / k`
    (keeping the best) and renormalize."""
    leg = np.asarray(legal, dtype=bool)
    out = np.where(leg, np.maximum(np.asarray(p, dtype=np.float64), 0.0), 0.0)
    s = out.sum(axis=-1, keepdims=True)
    out = np.where(s > 0.0, out / np.maximum(s, 1e-300), 0.0)
    t = float(temp)
    if t <= 0.0:
        mx = np.max(np.where(leg, out, -1.0), axis=-1, keepdims=True)
        out = np.where(leg & (out >= mx), 1.0, 0.0)
        s = out.sum(axis=-1, keepdims=True)
        out = np.where(s > 0.0, out / np.maximum(s, 1e-300), 0.0)
    elif t != 1.0:
        pos = leg & (out > 0.0)
        lp = np.where(pos, np.log(np.maximum(out, 1e-300)) / t, -np.inf)
        mx = np.max(lp, axis=-1, keepdims=True)
        mx = np.where(np.isfinite(mx), mx, 0.0)
        e = np.where(pos, np.exp(lp - mx), 0.0)
        s = e.sum(axis=-1, keepdims=True)
        out = np.where(s > 0.0, e / np.maximum(s, 1e-300), 0.0)
    c = float(clip)
    if c > 0.0:
        k = np.maximum(leg.sum(axis=-1, keepdims=True), 1)
        mx = np.max(out, axis=-1, keepdims=True)
        thr = np.minimum(c / k, mx)
        out = np.where(leg & (out >= thr), out, 0.0)
        s = out.sum(axis=-1, keepdims=True)
        out = np.where(s > 0.0, out / np.maximum(s, 1e-300), 0.0)
    return out


def win_minus_loss_np(vlogits: np.ndarray) -> np.ndarray:
    """`P(win) - P(loss)` in `[-1, 1]` from `(loss, draw, win)` logits `[B, 3]`."""
    x = np.asarray(vlogits, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    p = e / e.sum(axis=-1, keepdims=True)
    return (p[:, 2] - p[:, 0]).astype(np.float32)


def magnet_np(choices: np.ndarray, legal: np.ndarray, kind: str) -> np.ndarray:
    """Pure-NumPy magnet log-probs `[..., CHOICES]` (`-1e9` off legal)."""
    leg = np.asarray(legal, dtype=bool)
    leg_f = leg.astype(np.float64)
    if kind == "uniform":
        p = leg_f / np.maximum(leg_f.sum(axis=-1, keepdims=True), 1.0)
    elif kind == "attack_switch":
        move = ((np.asarray(choices, dtype=np.int64) & 3) == 1) & leg
        swap = leg & ~move
        nm = move.sum(axis=-1, keepdims=True)
        ns = swap.sum(axis=-1, keepdims=True)
        groups = np.maximum((nm > 0).astype(np.float64) + (ns > 0).astype(np.float64), 1.0)
        p = (move / np.maximum(nm, 1.0) + swap / np.maximum(ns, 1.0)) / groups
    else:
        raise ValueError(f"unknown magnet: {kind!r}")
    return np.where(leg, np.log(np.maximum(p, 1e-300)), -1e9)


def _softmax_masked(logits: np.ndarray, legal: np.ndarray) -> np.ndarray:
    x = np.where(legal, logits, -np.inf)
    m = np.max(x, axis=-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.where(legal, np.exp(x - m), 0.0)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-300)


def cell_means(total: np.ndarray, count: np.ndarray, legal: np.ndarray, shrink: float) -> np.ndarray:
    """Q `[a, b, N, M]` from cell sums and counts with hierarchical shrinkage."""
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rs, rc = total.sum(3, keepdims=True), count.sum(3, keepdims=True)
        cs, cc = total.sum(2, keepdims=True), count.sum(2, keepdims=True)
        bs, bc = total.sum((2, 3), keepdims=True), count.sum((2, 3), keepdims=True)
        block = np.where(bc > 0, bs / bc, 0.0)
        row = np.where(rc > 0, rs / rc, np.nan)
        col = np.where(cc > 0, cs / cc, np.nan)
        prior = np.nanmean(np.stack(np.broadcast_arrays(row, col)), 0)
        prior = np.where(np.isnan(prior), block, prior)
        q = (
            (total + shrink * prior) / (count + shrink)
            if shrink > 0
            else np.where(count > 0, total / count, prior)
        )
    return np.where(legal, q, 0.0)


def mmd(
    Q,
    w1,
    w2,
    m1,
    m2,
    lam1,
    lam2,
    legal1,
    legal2,
    l1=None,
    l2=None,
    eta=None,
    iters=2000,
    tol=1e-4,
    extra=True,
):
    """Extragradient MMD on G Bayesian games to the KL-regularized fixed point."""
    neg = -1e9

    def norm(l, legal):
        l = np.where(legal, l, neg)
        return l - np.logaddexp.reduce(l, -1, keepdims=True)

    m1, m2 = norm(m1, legal1), norm(m2, legal2)
    l1 = m1.copy() if l1 is None else norm(l1, legal1)
    l2 = m2.copy() if l2 is None else norm(l2, legal2)
    eta = (1.0 if extra else min(lam1, lam2) / 4) if not eta else eta
    Qw1 = Q * w1[None, :, None, None, None]
    Qw2 = Q * w2[None, None, :, None, None]

    def step(a1, a2, at1, at2):
        q1 = np.einsum("gabij,gbj->gai", Qw2, np.exp(at2))
        q2 = -np.einsum("gabij,gai->gbj", Qw1, np.exp(at1))
        return (
            norm((a1 + eta * q1 + eta * lam1 * m1) / (1 + eta * lam1), legal1),
            norm((a2 + eta * q2 + eta * lam2 * m2) / (1 + eta * lam2), legal2),
        )

    it = 0
    for it in range(1, iters + 1):
        p1, p2 = np.exp(l1), np.exp(l2)
        h1, h2 = step(l1, l2, l1, l2)
        n1, n2 = step(l1, l2, h1, h2) if extra else (h1, h2)
        d = max(np.abs(np.exp(n1) - p1).max(), np.abs(np.exp(n2) - p2).max())
        l1, l2 = n1, n2
        if d < tol:
            break
    p1, p2 = np.exp(l1), np.exp(l2)
    q1 = np.einsum("gabij,gbj->gai", Qw2, p2)
    q2 = -np.einsum("gabij,gai->gbj", Qw1, p1)
    return l1, l2, q1, q2, it


def bayes_nash_rd(
    Q: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    legal1: np.ndarray,
    legal2: np.ndarray,
    *,
    init_logits1: np.ndarray | None = None,
    init_logits2: np.ndarray | None = None,
    iterations: int = 500,
    lr: float = 1.0,
    lr_decay: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy Bayesian Replicator Dynamics (matches `oak.search.rby5_native`)."""
    omega = np.outer(w1, w2)[..., None]  # [A, B, 1]
    l1 = (
        np.where(legal1, 0.0, -np.inf)
        if init_logits1 is None
        else np.where(legal1, init_logits1.astype(np.float64), -np.inf)
    )
    l2 = (
        np.where(legal2, 0.0, -np.inf)
        if init_logits2 is None
        else np.where(legal2, init_logits2.astype(np.float64), -np.inf)
    )
    p1_total = np.zeros_like(l1)
    p2_total = np.zeros_like(l2)
    step_lr = float(lr)
    p1 = _softmax_masked(l1, legal1)
    p2 = _softmax_masked(l2, legal2)

    for _ in range(iterations):
        p1 = _softmax_masked(l1, legal1)
        p2 = _softmax_masked(l2, legal2)
        p1_total += p1
        p2_total += p2
        p1_ret = np.einsum("abij,bj->abi", Q, p2)
        p2_ret = -np.einsum("ai,abij->abj", p1, Q)
        p1_val = np.einsum("ai,abi->ab", p1, p1_ret)[..., None]
        p1_adv = p1_ret - p1_val
        p2_adv = p2_ret + p1_val
        l1 = np.where(legal1, l1 + step_lr * np.sum(p1_adv * omega, axis=1), -np.inf)
        l2 = np.where(legal2, l2 + step_lr * np.sum(p2_adv * omega, axis=0), -np.inf)
        step_lr *= lr_decay

    p1_avg = p1_total / max(1, iterations)
    p2_avg = p2_total / max(1, iterations)
    q1_avg = np.einsum("abij,b,bj->ai", Q, w2, p2_avg)
    q2_avg = -np.einsum("abij,a,ai->bj", Q, w1, p1_avg)
    return p1_avg, p2_avg, p1, p2, q1_avg, q2_avg


def gather_rows(obs: dict, rows: np.ndarray, keys=("request", "state", "choices", "n")) -> dict:
    """Gather rows `rows` of a decisions dict (ragged `tokens` by `offsets`)."""
    off = obs["offsets"]
    parts = [obs["tokens"][off[r] : off[r + 1]] for r in rows]
    lens = np.array([len(x) for x in parts], np.int64)
    out = {k: obs[k][rows] for k in keys if k in obs}
    out["tokens"] = np.concatenate(parts) if len(parts) else obs["tokens"][:0]
    out["offsets"] = np.r_[0, np.cumsum(lens)].astype(np.int64)
    return out


def subset_obs(obs: dict, rows: np.ndarray) -> dict:
    """Slice a full rollout decisions dict to `rows`."""
    off = obs["offsets"]
    parts = [obs["tokens"][off[r] : off[r + 1]] for r in rows]
    lens = np.array([len(x) for x in parts], np.int64)
    out = {k: v[rows] for k, v in obs.items() if k not in ("tokens", "offsets")}
    out["tokens"] = np.concatenate(parts) if len(parts) else obs["tokens"][:0]
    out["offsets"] = np.r_[0, np.cumsum(lens)].astype(np.int64)
    return out


def _sample_probs(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    c = np.cumsum(probs, axis=-1)
    u = rng.random(len(probs))[:, None] * c[:, -1:]
    return np.minimum((u >= c).sum(axis=-1), (probs > 0).sum(axis=-1) - 1).astype(np.uint8)


class NativeSearch:
    """Torch-free search for `birch.arena.main` using `birch.nn.cpp.Actor` and
    `birch.env.Rollouts`."""

    def __init__(
        self,
        net,
        teams: list[str],
        cfg: NativeSearchConfig = NativeSearchConfig(),
        *,
        shards: int = 16,
        threads: int = 4,
        ratio: float = 1.0,
        seed: int = 0,
    ):
        if cfg.algo not in ALGOS:
            raise ValueError(f"unknown algo: {cfg.algo!r} (expected {ALGOS})")
        self.net = net
        self.cfg = cfg
        c = net.config
        self.r = birch.env.Rollouts(
            list(teams),
            int(c["window"]) - 1,
            shards=shards,
            threads=threads,
            state=bool(c["state"]),
            ratio=ratio,
        )
        self.actor: cpp.Actor | None = None
        self.rng = np.random.default_rng(seed)
        self.last_timing: dict[str, float] = {}
        self.last_rollouts: int = 0
        self.last_evals: int = 0

    def _actor(self, battles: int) -> cpp.Actor:
        if self.actor is None or self.actor.slots < 2 * battles:
            self.actor = cpp.Actor(self.net, max(battles, 64), rng=self.rng)
        return self.actor

    def _run_chunked(self, actor: cpp.Actor, obs: dict, key: np.ndarray, t: np.ndarray, decide: bool):
        D = len(obs["n"])
        rows = max(1, int(self.cfg.act_rows))
        if D <= rows:
            return actor.run(obs, key, t, decide=decide)
        logits_parts, val_parts = [], []
        for i in range(0, D, rows):
            sl = np.arange(i, min(i + rows, D))
            sub = gather_rows(obs, sl)
            out = actor.run(sub, key[sl], t[sl], decide=decide)
            if decide:
                logits_parts.append(out[0])
                val_parts.append(out[1])
        if not decide:
            return None
        return np.concatenate(logits_parts, axis=0), np.concatenate(val_parts, axis=0)

    def prefill(self, actor: cpp.Actor, keys: np.ndarray, lay: dict) -> int:
        """Runs each world/type's history summaries into `actor`'s KV cache at
        `keys` via `_net.act(..., decide=False)`. Returns total summary rows run."""
        summaries = lay["summaries"]
        off = lay["offsets"]
        count = np.diff(summaries)
        actor.game[keys] = 0
        actor.t[keys] = lay["t0"].astype(np.int64)
        tokens = lay["tokens"]
        req = lay["request"]
        evals = 0
        steps = int(count.max()) if len(count) else 0
        for j in range(steps):
            w = np.flatnonzero(count > j)
            s = summaries[w] + j
            parts = [tokens[off[si] : off[si + 1]] for si in s]
            lens = np.array([len(x) for x in parts], np.int64)
            flat = np.concatenate(parts) if len(parts) and lens.sum() else tokens[:0]
            offs = np.r_[0, np.cumsum(lens)].astype(np.int64)
            sub = {
                "tokens": flat,
                "offsets": offs,
                "request": req[s],
                "choices": np.zeros((len(w), CHOICES), np.uint8),
                "n": np.ones(len(w), np.uint8),
            }
            k = keys[w]
            self._run_chunked(actor, sub, k, actor.t[k], decide=False)
            evals += len(w)
        return evals

    def _act_rollout_step(self, actor: cpp.Actor, obs: dict) -> tuple[np.ndarray, np.ndarray, int]:
        """Run one batched rollout step (chunked by `act_rows`), returning
        `(picks u8 [D], win_minus_loss f32 [D], D)`."""
        D = len(obs["n"])
        if D == 0:
            return np.zeros(0, np.uint8), np.zeros(0, np.float32), 0
        rows = max(1, int(self.cfg.act_rows))
        c = self.cfg
        use_clip = c.rollout_temp != 1.0 or c.rollout_clip > 0.0

        def _one(sub: dict) -> tuple[np.ndarray, np.ndarray]:
            key, t = actor.positions(sub)
            logits, val = actor.run(sub, key, t, decide=True)
            logp = cpp.log_softmax(logits)
            if use_clip:
                legal = np.arange(CHOICES)[None] < sub["n"][:, None]
                probs = clip_policy_np(np.exp(logp.astype(np.float64)), legal, c.rollout_clip, temp=c.rollout_temp)
                picks = _sample_probs(probs, self.rng)
            else:
                picks = cpp.sample(logp, self.rng)
            return picks, win_minus_loss_np(val)

        if D <= rows:
            p, v = _one(obs)
            return p, v, D
        ps, vs = [], []
        for i in range(0, D, rows):
            p, v = _one(subset_obs(obs, np.arange(i, min(i + rows, D))))
            ps.append(p)
            vs.append(v)
        return np.concatenate(ps), np.concatenate(vs), D

    def _rollout_loop(self, actor: cpp.Actor, seed: int) -> tuple[int, int]:
        r = self.r
        out = r.start(seed)
        steps = 0
        evals = 0
        while len(out["n"]):
            picks, vals, d = self._act_rollout_step(actor, out)
            evals += d
            out = r.step(picks, vals)
            steps += 1
        assert r.done
        return steps, evals

    def _pick_action(self, p: np.ndarray, legal: np.ndarray, rng: np.random.Generator) -> int:
        if self.cfg.greedy:
            return int(np.argmax(np.where(legal, p, -1.0)))
        ps = float(p.sum())
        if ps <= 0.0 or not np.isfinite(ps):
            return int(np.argmax(np.where(legal, p, -1.0)))
        return int(rng.choice(CHOICES, p=p / ps))

    @staticmethod
    def _marginal_mmd(x: dict, lk: str, mk: str, gk: str) -> np.ndarray:
        """Marginal log-policy `[types, CHOICES]` for `mmd_team` or `mmd_pair`."""
        l = x[mk] if x[lk] is None else x[lk]
        if l.ndim == 3:
            A, B = x["A"], x["B"]
            p = np.exp(l.reshape(A, B, CHOICES))
            m = p.mean(axis=1) if lk == "l1" else p.mean(axis=0)
            return np.where(x[gk], np.log(np.maximum(m, 1e-300)), -1e9)
        g = x[gk]
        x0 = np.where(g, l, -1e9)
        mx = np.max(x0, axis=-1, keepdims=True)
        e = np.where(g, np.exp(x0 - mx), 0.0)
        return np.where(
            g, x0 - mx - np.log(np.maximum(e.sum(-1, keepdims=True), 1e-300)), -1e9
        )

    def search_client(
        self,
        client,
        real_actor: cpp.Actor,
        key: int,
        obs: dict,
        logp: np.ndarray,
        *,
        budget: int | None = None,
        seed: int | None = None,
    ) -> tuple[int, np.ndarray, np.ndarray, float] | None:
        """Run search for a single `birch.client.Client` decision.

        `real_actor` must already have run on `obs` at cache slot `key`, producing
        `logp` `[CHOICES]`. Returns `(pick, probs [CHOICES], q [CHOICES], v)` or
        `None` if the decision cannot be searched (caller plays net policy).
        """
        if not self.r.searchable_client(client):
            return None
        c = self.cfg
        eff_budget = int(c.budget if budget is None else budget)
        seed = int(self.rng.integers(1 << 62)) if seed is None else int(seed)
        t0 = time.perf_counter()

        if c.algo == "vanilla":
            return self._search_vanilla(client, real_actor, key, obs, logp, eff_budget, seed, t0)
        return self._search_joint(client, real_actor, key, obs, logp, eff_budget, seed, t0)

    def _search_vanilla(
        self,
        client,
        real_actor: cpp.Actor,
        key: int,
        obs: dict,
        logp: np.ndarray,
        budget: int,
        seed: int,
        t0: float,
    ):
        c = self.cfg
        r = self.r
        n = int(obs["n"][0])
        legal = np.arange(CHOICES) < n
        worlds = c.worlds if c.worlds > 0 else max(1, budget // max(1, c.reps * n))

        r.clear()
        r.add_client(client, worlds, c.reps, c.depth, seed)
        lay = r.layout()
        N = int(r.rollouts)
        t1 = time.perf_counter()
        if N == 0:
            return None

        actor = self._actor(N)
        world_of = lay["world"].astype(np.int64)
        us = int(client.viewer())
        idx = np.arange(N, dtype=np.int64)
        ours = idx * 2 + us
        foes = idx * 2 + (1 - us)

        # Copy our real actor's KV cache to all rollouts
        actor.k[:, ours] = real_actor.k[:, key][:, None]
        actor.v[:, ours] = real_actor.v[:, key][:, None]
        actor.t[ours] = real_actor.t[key]
        actor.game[ours] = 0

        # Prefill each world's foe history once, then copy to its rollouts
        _, first = np.unique(world_of, return_index=True)
        first_keys = idx[first] * 2 + (1 - us)
        evals = self.prefill(actor, first_keys, lay)
        fk = first_keys[world_of]
        actor.k[:, foes] = actor.k[:, fk]
        actor.v[:, foes] = actor.v[:, fk]
        actor.t[foes] = actor.t[fk]
        actor.game[foes] = 0
        t2 = time.perf_counter()

        _, roll_evals = self._rollout_loop(actor, seed + 1)
        evals += roll_evals
        t3 = time.perf_counter()

        q_raw = np.asarray(r.q(0), dtype=np.float64)
        if len(q_raw) != n:
            return None
        q = np.zeros(CHOICES, dtype=np.float64)
        q[:n] = q_raw
        rho = magnet_np(obs["choices"][0], legal, c.magnet)
        lam = c.alpha + c.beta
        lp64 = np.where(legal, logp.astype(np.float64), 0.0)
        logits = (q + c.alpha * rho + c.beta * lp64) / lam
        p = _softmax_masked(logits, legal)
        p = clip_policy_np(p, legal, c.clip, temp=c.temp)
        pick = self._pick_action(p, legal, self.rng)
        v = float(np.sum(p * q))
        t4 = time.perf_counter()

        self.last_rollouts = N
        self.last_evals = evals
        self.last_timing = {
            "sample": t1 - t0,
            "prefill": t2 - t1,
            "rollouts": t3 - t2,
            "solve": t4 - t3,
            "total": t4 - t0,
        }
        return pick, p.astype(np.float32), q, v

    def _search_joint(
        self,
        client,
        real_actor: cpp.Actor,
        key: int,
        obs: dict,
        logp: np.ndarray,
        budget: int,
        seed: int,
        t0: float,
    ):
        c = self.cfg
        r = self.r
        r.clear()
        r.add_joint_client(client, c.types_a, c.types_b, c.depth, seed)
        lay = r.joint_layout()
        t_sample = time.perf_counter()

        Y = len(lay["n"])
        if Y == 0 or len(lay["a"]) == 0:
            return None
        A = int(lay["a"][0])
        B = int(lay["b"][0])
        if A == 0 or B == 0:
            return None

        rd_budgets = round_budgets(budget, c.rounds)
        rmax = max(rd_budgets)
        # Rollout i uses keys 2i, 2i+1; type y uses 2*rmax + y
        actor = self._actor(rmax + (Y + 1) // 2)
        tkeys = 2 * rmax + np.arange(Y, dtype=np.int64)
        us = int(client.viewer())
        first = int(lay["first"][0])

        # 1. Prefill every type's history into tkeys, then copy A0 from real_actor
        evals = self.prefill(actor, tkeys, lay)
        real_y = np.flatnonzero(lay["real"])
        if len(real_y):
            rk = tkeys[real_y]
            actor.k[:, rk] = real_actor.k[:, key][:, None]
            actor.v[:, rk] = real_actor.v[:, key][:, None]
            actor.t[rk] = real_actor.t[key]
            actor.game[rk] = 0

        # 2. Root policy for every type (advances KV cache for deciding non-real types)
        n_t = lay["n"].astype(np.int64)
        legal_np = np.arange(CHOICES)[None] < n_t[:, None]
        lp_np = np.where(legal_np, 0.0, -1e9)
        lp_np[:, 0] = 0.0
        lp_np = lp_np - np.logaddexp.reduce(lp_np, axis=-1, keepdims=True)

        dec = np.flatnonzero((lay["decides"] > 0) & (lay["real"] == 0))
        if len(dec):
            sub_all = {
                "tokens": lay["dec_tokens"],
                "offsets": lay["dec_offsets"],
                "request": lay["dec_request"],
                "choices": lay["choices"],
                "n": lay["n"],
            }
            if "dec_state" in lay:
                sub_all["state"] = lay["dec_state"]
            sub = gather_rows(sub_all, dec)
            dk = tkeys[dec]
            logits, _ = self._run_chunked(actor, sub, dk, actor.t[dk], decide=True)
            lp_np[dec] = cpp.log_softmax(logits).astype(np.float64)
            evals += len(dec)
        if len(real_y):
            lp_np[real_y] = logp.astype(np.float64)
        t_prefill = time.perf_counter()

        ya = first + np.arange(A, dtype=np.int64)
        yb = first + A + np.arange(B, dtype=np.int64)
        g1, g2 = legal_np[ya], legal_np[yb]
        rng = np.random.default_rng(seed)

        is_mmd = c.algo in ("mmd_team", "mmd_pair")
        is_rd_mat = c.algo == "rd_mat"
        per_pair = c.algo == "mmd_pair"

        if is_mmd:
            rho_np = magnet_np(lay["choices"], legal_np, c.magnet)
            lp_clean = np.where(legal_np, lp_np, -1e9)
            beta2 = c.beta if c.foe_beta < 0 else c.foe_beta
            lam1, lam2 = c.alpha + c.beta, c.alpha + beta2
            x = dict(
                A=A,
                B=B,
                m1=(c.alpha * rho_np[ya] + c.beta * lp_clean[ya]) / lam1,
                m2=(c.alpha * rho_np[yb] + beta2 * lp_clean[yb]) / lam2,
                g1=g1,
                g2=g2,
                total=np.zeros((A, B, CHOICES, CHOICES), dtype=np.float64),
                count=np.zeros((A, B, CHOICES, CHOICES), dtype=np.float64),
                l1=None,
                l2=None,
            )
        else:
            lp_rd = np.where(legal_np, lp_np, -np.inf)
            init1 = lp_rd[ya] if c.init_from_net else np.where(g1, 0.0, -np.inf)
            init2 = lp_rd[yb] if c.init_from_net else np.where(g2, 0.0, -np.inf)
            p1 = _softmax_masked(init1, g1)
            p2 = _softmax_masked(init2, g2)
            l1, l2 = init1.copy(), init2.copy()
            p1_sum = np.zeros_like(p1)
            total = np.zeros((A, B, CHOICES, CHOICES), dtype=np.float64)
            count = np.zeros((A, B, CHOICES, CHOICES), dtype=np.float64)
            w1 = np.full(A, 1.0 / A)
            w2 = np.full(B, 1.0 / B)
            step_lr = float(c.rd_lr)

        q1_a0 = np.zeros(CHOICES, dtype=np.float64)
        t_copy = 0.0
        t_roll = 0.0
        t_solve = 0.0
        total_rollouts = 0

        for rd, per_round in enumerate(rd_budgets):
            tr0 = time.perf_counter()
            if is_mmd:
                p1_s = np.exp(self._marginal_mmd(x, "l1", "m1", "g1"))
                p2_s = np.exp(self._marginal_mmd(x, "l2", "m2", "g2"))
            else:
                p1_s, p2_s = p1, p2
            u1 = g1 / np.maximum(g1.sum(-1, keepdims=True), 1.0)
            u2 = g2 / np.maximum(g2.sum(-1, keepdims=True), 1.0)
            s1 = (1.0 - c.floor) * p1_s + c.floor * u1
            s2 = (1.0 - c.floor) * p2_s + c.floor * u2
            prob = (s1[:, None, :, None] * s2[None, :, None, :]) / (A * B)
            prob_sum = float(prob.sum())
            if prob_sum <= 0.0:
                break
            counts = rng.multinomial(per_round, prob.reshape(-1) / prob_sum).reshape(prob.shape)
            cells = [
                (0, a, b, ci, cj, int(counts[a, b, ci, cj]))
                for a, b, ci, cj in zip(*np.nonzero(counts))
            ]
            r.clear_rollouts()
            r.schedule(np.array(cells, np.int64).reshape(-1, 6))

            # Copy type caches into scheduled rollouts' slots
            vals = r.joint_values()
            N = len(vals["root"])
            idx = np.arange(N, dtype=np.int64)
            ours = idx * 2 + us
            foes = idx * 2 + (1 - us)
            ka = tkeys[first + vals["a"].astype(np.int64)]
            kb = tkeys[first + A + vals["b"].astype(np.int64)]
            for dst, sk in ((ours, ka), (foes, kb)):
                actor.k[:, dst] = actor.k[:, sk]
                actor.v[:, dst] = actor.v[:, sk]
                actor.t[dst] = actor.t[sk]
                actor.game[dst] = 0
            tr1 = time.perf_counter()
            t_copy += tr1 - tr0

            _, rd_evals = self._rollout_loop(actor, seed + 1 + rd)
            evals += rd_evals
            vals = r.joint_values()
            alive = vals["dead"] == 0
            total_rollouts += int(alive.sum())
            tr2 = time.perf_counter()
            t_roll += tr2 - tr1

            a_idx = vals["a"][alive]
            b_idx = vals["b"][alive]
            ci_idx = vals["action"][alive]
            cj_idx = vals["foe_action"][alive]
            v_arr = vals["value"][alive].astype(np.float64)

            if is_mmd:
                if len(a_idx):
                    np.add.at(x["total"], (a_idx, b_idx, ci_idx, cj_idx), v_arr)
                    np.add.at(x["count"], (a_idx, b_idx, ci_idx, cj_idx), 1.0)
                g12 = g1[:, None, :, None] & g2[None, :, None, :]
                Q = cell_means(x["total"], x["count"], g12, c.shrink)[None]
                eta = c.eta if c.eta > 0 else (1.0 if c.extra else min(lam1, lam2) / 4.0)
                if not per_pair:
                    l1_m, l2_m, q1_m, _, _ = mmd(
                        Q,
                        np.full(A, 1.0 / A),
                        np.full(B, 1.0 / B),
                        x["m1"][None],
                        x["m2"][None],
                        lam1,
                        lam2,
                        g1[None],
                        g2[None],
                        l1=None if x["l1"] is None else x["l1"][None],
                        l2=None if x["l2"] is None else x["l2"][None],
                        eta=eta,
                        iters=c.mmd_iters,
                        tol=c.mmd_tol,
                        extra=c.extra,
                    )
                    x["l1"], x["l2"] = l1_m[0], l2_m[0]
                    q1_a0 = q1_m[0, 0]
                else:
                    AB = A * B
                    m1_p = np.repeat(x["m1"], B, axis=0).reshape(AB, 1, CHOICES)
                    m2_p = np.tile(x["m2"], (A, 1)).reshape(AB, 1, CHOICES)
                    g1_p = np.repeat(g1, B, axis=0).reshape(AB, 1, CHOICES)
                    g2_p = np.tile(g2, (A, 1)).reshape(AB, 1, CHOICES)
                    Q_p = Q.reshape(AB, 1, 1, CHOICES, CHOICES)
                    l1_m, l2_m, q1_m, _, _ = mmd(
                        Q_p,
                        np.ones(1),
                        np.ones(1),
                        m1_p,
                        m2_p,
                        lam1,
                        lam2,
                        g1_p,
                        g2_p,
                        l1=x["l1"],
                        l2=x["l2"],
                        eta=eta,
                        iters=c.mmd_iters,
                        tol=c.mmd_tol,
                        extra=c.extra,
                    )
                    x["l1"], x["l2"] = l1_m, l2_m
                    q1_a0 = q1_m[:B, 0].mean(0)
            elif is_rd_mat:
                if len(a_idx):
                    np.add.at(total, (a_idx, b_idx, ci_idx, cj_idx), v_arr)
                    np.add.at(count, (a_idx, b_idx, ci_idx, cj_idx), 1.0)
                g12 = g1[:, None, :, None] & g2[None, :, None, :]
                Q = cell_means(total, count, g12, c.shrink)
                p1_avg, p2_avg, p1_last, p2_last, q1_avg, _ = bayes_nash_rd(
                    Q,
                    w1,
                    w2,
                    g1,
                    g2,
                    init_logits1=init1,
                    init_logits2=init2,
                    iterations=c.rd_iters,
                    lr=c.rd_lr,
                    lr_decay=c.rd_lr_decay,
                )
                p1 = p1_avg if c.use_avg else p1_last
                p2 = p2_avg if c.use_avg else p2_last
                q1_a0 = q1_avg[0]
            else:
                # rd_samp: sample-based EXP3-IX Bayesian Replicator Dynamics
                p1_cur = _softmax_masked(l1, g1)
                p2_cur = _softmax_masked(l2, g2)
                p1_sum += p1_cur

                q1_hat = np.zeros((A, CHOICES), dtype=np.float64)
                n1_type = np.zeros(A, dtype=np.float64)
                q2_hat = np.zeros((B, CHOICES), dtype=np.float64)
                n2_type = np.zeros(B, dtype=np.float64)
                if len(a_idx):
                    w_opp = p2_cur[b_idx, cj_idx] / np.maximum(s2[b_idx, cj_idx], 1e-12)
                    iw1 = (v_arr * w_opp) / (s1[a_idx, ci_idx] + c.ix_gamma)
                    np.add.at(q1_hat, (a_idx, ci_idx), iw1)
                    np.add.at(n1_type, a_idx, 1.0)
                    q1_hat /= np.maximum(n1_type[:, None], 1.0)

                    w_own = p1_cur[a_idx, ci_idx] / np.maximum(s1[a_idx, ci_idx], 1e-12)
                    iw2 = (-v_arr * w_own) / (s2[b_idx, cj_idx] + c.ix_gamma)
                    np.add.at(q2_hat, (b_idx, cj_idx), iw2)
                    np.add.at(n2_type, b_idx, 1.0)
                    q2_hat /= np.maximum(n2_type[:, None], 1.0)

                adv1 = q1_hat - (p1_cur * q1_hat).sum(axis=-1, keepdims=True)
                adv2 = q2_hat - (p2_cur * q2_hat).sum(axis=-1, keepdims=True)
                l1 = np.where(g1, l1 + step_lr * adv1, -np.inf)
                l2 = np.where(g2, l2 + step_lr * adv2, -np.inf)
                p1 = _softmax_masked(l1, g1)
                p2 = _softmax_masked(l2, g2)
                q1_a0 = q1_hat[0]
                step_lr *= c.rd_lr_decay
            t_solve += time.perf_counter() - tr2

        if total_rollouts == 0:
            return None

        if is_mmd:
            l0 = self._marginal_mmd(x, "l1", "m1", "g1")[0]
            p_out = _softmax_masked(l0, g1[0])
        elif is_rd_mat or not c.use_avg:
            p_out = p1[0]
        else:
            p_out = p1_sum[0] / max(1, len(rd_budgets))

        p_out = clip_policy_np(p_out, g1[0], c.clip, temp=c.temp)
        pick = self._pick_action(p_out, g1[0], rng)
        v = float(np.sum(p_out * q1_a0))
        t_end = time.perf_counter()

        self.last_rollouts = total_rollouts
        self.last_evals = evals
        self.last_timing = {
            "sample": t_sample - t0,
            "prefill": t_prefill - t_sample + t_copy,
            "rollouts": t_roll,
            "solve": t_solve,
            "total": t_end - t0,
        }
        return pick, p_out.astype(np.float32), q1_a0, v

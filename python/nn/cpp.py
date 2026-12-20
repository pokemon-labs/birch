"""CausalActor (python/nn/causal.py) on the C++ net (src/net.hpp, module
birch._ext._net), numpy only (2026-11-28, from ataraxos's arena/actor.py in
oak); `load(path, gpu=True)` puts it on the GPU (Metal, macOS) after
`check_gpu`.

The same cache semantics: each layer's keys and values per (battle,
player) slot, a ring of the last window - 1 positions (`k`, `v` [layers,
slots, window - 1, d] float32), each slot's next position `t` and its
`game` (a new game restarts the slot at position 0). The search reads and
copies these arrays directly, as it does the torch actor's tensors.

`act` returns (picks u8 [D], log-probs f32 [D, CHOICES] (-inf past n),
value logits f32 [D, 3]), numpy throughout; picks are drawn from `rng`
(numpy's Generator), or the argmax with `greedy`."""

import numpy as np

from birch._ext import _net


def log_softmax(x):
    m = x.max(-1, keepdims=True)
    z = np.log(np.exp(x - m).sum(-1, keepdims=True))
    return x - m - z


def sample(logp, rng):
    """One draw per row from exp(logp)."""
    p = np.exp(logp.astype(np.float64))
    c = np.cumsum(p, -1)
    u = rng.random(len(p))[:, None] * c[:, -1:]
    return np.minimum((u >= c).sum(-1), (p > 0).sum(-1) - 1).astype(np.uint8)


class Actor:
    def __init__(self, net, battles: int, rng=None):
        self.net = net
        c = net.config
        self.c = c
        self.R = c["window"] - 1
        self.slots = battles * 2
        self.k = _net.alloc_cache(c["causal_depth"], self.slots, self.R, c["d"])
        self.v = _net.alloc_cache(c["causal_depth"], self.slots, self.R, c["d"])
        self.t = np.zeros(self.slots, np.int64)
        self.game = np.full(self.slots, -1, np.int64)
        self.rng = rng if rng is not None else np.random.default_rng()

    def positions(self, obs):
        """The rows' cache keys and positions; marks their games."""
        key = obs["battle"].astype(np.int64) * 2 + obs["player"]
        game = obs["game"].astype(np.int64)
        new = self.game[key] != game
        self.game[key] = game
        return key, np.where(new, 0, self.t[key])

    def run(self, obs, key, t, decide=True):
        """The net on rows `obs` at cache keys `key`, positions `t`; advances t."""
        out = self.net.act(obs["tokens"], obs["offsets"], obs["request"], obs.get("state") if self.c["state"] else None,
                           obs["choices"], obs["n"], key, t, self.k, self.v, decide)
        self.t[key] = t + 1
        return out

    def prefill(self, seq_offsets, tokens, offsets, request, keys, t0):
        """Batched causal prefill for `len(keys)` sequences; advances t."""
        self.net.prefill(seq_offsets, tokens, offsets, request, keys, t0, self.k, self.v)
        self.t[keys] = t0 + np.diff(seq_offsets)

    def act(self, obs, greedy=False):
        D = len(obs["n"])
        if D == 0:
            return np.zeros(0, np.uint8), np.zeros((0, _net.CHOICES), np.float32), np.zeros((0, 3), np.float32)
        key, t = self.positions(obs)
        logits, value = self.run(obs, key, t)
        logp = log_softmax(logits)
        picks = logp.argmax(-1).astype(np.uint8) if greedy else sample(logp, self.rng)
        return picks, logp, value


def load(path, threads=None, gpu=False, fp16=False):
    """The net from export.py's file, its loops on `threads` threads; with
    `gpu`, on the GPU when check_gpu passes (else the CPU, with a warning)."""
    if threads:
        _net.set_threads(int(threads))
    net = _net.Net(path)
    if gpu:
        ok, how = check_gpu(net, fp16=fp16)
        if not ok:
            import warnings
            warnings.warn(f"net: the GPU is off ({how})")
    return net


def probe_obs(rng, D=24, lines=40):
    """A random batch with every index in range (check_gpu's): line counts
    past max_lines, masked lines (KIND 0), all choice kinds."""
    lens = rng.integers(0, lines, D)
    T = int(lens.sum())
    # src/tokens.hpp's columns: KIND SUB SUB2 ACTOR OTHER MOVE MOVE2 SPECIES ITEM ABILITY ABILITY2 NUM HP MAX_HP STATUS
    hi = [76, 256, 256, 17, 17, 371, 371, 390, 75, 78, 78, 300, 400, 400, 256]
    tokens = np.stack([rng.integers(0, h, T) for h in hi], 1).astype(np.int16)
    request = rng.integers(0, 17, (D, _net.REQUEST_FIELDS)).astype(np.int16)
    request[:, 0] = rng.integers(0, 3, D)
    state = rng.integers(0, 17, (D, _net.STATE_FIELDS)).astype(np.int16)
    n = rng.integers(1, _net.CHOICES + 1, D).astype(np.uint8)
    moves = [(s << 2) | 1 for s in range(5)]
    switches = [(s << 2) | 2 for s in range(1, 7)]
    choices = rng.choice(moves + switches, (D, _net.CHOICES)).astype(np.uint8)
    return {"tokens": tokens, "offsets": np.r_[0, np.cumsum(lens)].astype(np.int64), "request": request,
            "state": state, "choices": choices, "n": n}


def check_gpu(net, seed=0, tol=None, fp16=False):
    """The GPU forward against the CPU's on random batches (random caches,
    positions before and past the window, a prefill): (ok, the max
    difference over each output's scale, or why the GPU is off).
    Leaves the net on the GPU only when ok."""
    if tol is None:
        tol = 3e-2 if fp16 else 2e-3
    rng = np.random.default_rng(seed)
    c = net.config
    R, L, d = c["window"] - 1, c["causal_depth"], c["d"]
    worst = 0.0
    for step in range(3):
        obs = probe_obs(rng)
        D = len(obs["n"])
        S = ((2 * D + 7) // 4) * 4
        k_init = rng.standard_normal((L, S, R, d)).astype(np.float32)
        v_init = rng.standard_normal((L, S, R, d)).astype(np.float32)
        keys = rng.permutation(S)[:D].astype(np.int64)
        t = rng.integers(0, 3 * R + 2, D).astype(np.int64)
        st = obs["state"] if c["state"] else None
        out = {}
        for gpu in (False, True):
            why = net.set_gpu(gpu, fp16) if gpu else net.set_gpu(False)
            if why:
                return False, why
            kk = _net.alloc_cache(L, S, R, d)
            vv = _net.alloc_cache(L, S, R, d)
            kk[...] = k_init
            vv[...] = v_init
            res = net.act(obs["tokens"], obs["offsets"], obs["request"], st, obs["choices"], obs["n"], keys, t,
                          kk, vv, step != 2)
            out[gpu] = (res, kk, vv)
        (r0, k0, v0), (r1, k1, v1) = out[False], out[True]
        def rel(a, b):  # max |a - b| over a's scale
            return float(np.abs(a - b).max() / max(1.0, float(np.abs(a).max())))

        diffs = [rel(k0, k1), rel(v0, v1)]
        if r0 is not None:
            fin = np.isfinite(r0[0])
            if not (fin == np.isfinite(r1[0])).all():
                net.set_gpu(False)
                return False, "legal sets differ"
            diffs += [rel(np.where(fin, r0[0], 0), np.where(fin, r1[0], 0)), rel(r0[1], r1[1])]
        worst = max(worst, max(float(x) for x in diffs))

    # Also verify batched causal prefill parity
    Y = 6
    seq_lens = rng.integers(1, min(R, 12) + 1, Y)
    seq_off = np.r_[0, np.cumsum(seq_lens)].astype(np.int64)
    p_obs = probe_obs(rng, D=int(seq_off[-1]), lines=24)
    S = 16
    p_keys = rng.permutation(S)[:Y].astype(np.int64)
    p_t0 = rng.integers(0, 2 * R, Y).astype(np.int64)
    p_out = {}
    for gpu in (False, True):
        why = net.set_gpu(gpu, fp16) if gpu else net.set_gpu(False)
        if why:
            return False, why
        kk = _net.alloc_cache(L, S, R, d)
        vv = _net.alloc_cache(L, S, R, d)
        net.prefill(seq_off, p_obs["tokens"], p_obs["offsets"], p_obs["request"], p_keys, p_t0, kk, vv)
        p_out[gpu] = (kk, vv)
    pk0, pv0 = p_out[False]
    pk1, pv1 = p_out[True]
    worst = max(
        worst,
        float(np.abs(pk0 - pk1).max() / max(1.0, float(np.abs(pk0).max()))),
        float(np.abs(pv0 - pv1).max() / max(1.0, float(np.abs(pv0).max()))),
    )

    ok = worst <= tol
    net.set_gpu(ok, fp16) if ok else net.set_gpu(False)
    return ok, worst

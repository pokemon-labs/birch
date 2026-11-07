"""The causal net ("cs", 2026-10-26), the default architecture: a faster
successor to the HistoryNet (run D's net, removed 2026-10-30) for training
on one 4090 (the user's ask: under 5M parameters, the same input; a causal
history encoder, the user's idea).

  1. LineEncoder and UpdateEncoder (python/nn/encoders.py): one summary per
     update, from the update's lines and the request that ends it.
  2. History: `causal_depth` pre-LN layers over a player's summaries, each
     attending to itself and the `window - 1` before it, with learned
     positions by decision index in the game. Causal, so the actor keeps
     each layer's keys and values per (battle, player) and a decision costs
     one new position; the learner runs one pass per trajectory.
  3. Decision block (`history_encoder`, the checkpoints' name): `depth`
     layers over [value, the history's output, the 11 request tokens, and
     with `state` the 9 bookkeeping tokens (src/state_tokens.hpp: the field,
     the two actives, the foe's 6 Pokémon)], then the heads.
  4. Value: W/D/L logits, (loss, draw, win) (the user's, 2026-10-27: draws
     happen in stall against stall), by cross-entropy against TD(lambda)
     returns over the distribution (python/rl/buffer.py).

Measured on the 4090 (2026-10-26, D's data, 2048 games): the learner 2.4 s
an iteration against the HistoryNet's 8.2 s; the actor 130k decisions/s
CUDA-graphed at 8192 battles against 26k.

Sections: Net (CausalConfig, CausalPolicy, SIZES), Learner (DeviceData,
learner_forward), Actor (CausalActor).
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from birch.nn import (ACTIVE_FIELDS, ACTIVE_MOVES, CHOICES, FIELD_FIELDS, MON_FIELDS, REQUEST_TOKENS,
                      SIDE_CONDITIONS, STATE_FLAGS, STATE_TOKENS)
from birch.nn.encoders import Config, Encoders, buckets, pad_chunks, targets, transformer

TYPES = 32  # past hoenn's Type count

# lines per update are padded up to one of these (the learner's shapes stay
# few, so the compiled graphs don't multiply)
LINE_EDGES = (8, 16, 32)


# ---------------------------------------------------------------- Net


@dataclass
class CausalConfig(Config):
    d: int = 256
    heads: int = 4
    ff: int = 768
    depth: int = 1          # the decision block
    update_depth: int = 2
    field_d: int = 32
    line_ff: int = 512
    max_lines: int = 32     # 31 seen at most on D's games (2026-10-26)
    causal_depth: int = 2
    window: int = 32        # a decision attends to itself and the 31 before
    max_pos: int = 256      # decision index in the game, clamped
    state: bool = True


SIZES = {
    "cs": CausalConfig(),  # the measured default
    "cs2": CausalConfig(depth=5, causal_depth=4),  # CS2 (the user, 2026-10-27)
    "cs_tiny": CausalConfig(d=32, heads=2, ff=64, field_d=8, line_ff=32, window=6),  # CPU smoke tests
}


class CausalLayer(nn.Module):
    """Pre-LN self-attention over a player's summaries, causal within a
    sliding window; `step` runs one new position against cached keys and
    values."""

    def __init__(self, c: CausalConfig):
        super().__init__()
        d = c.d
        self.h = c.heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, c.ff), nn.GELU(), nn.Linear(c.ff, d))

    def heads(self, x):  # [..., n, d] -> [..., h, n, d/h]
        return x.unflatten(-1, (self.h, -1)).transpose(-3, -2)

    def forward(self, x, allowed):
        """x [G, T, d], allowed [T, T] bool."""
        q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)
        a = F.scaled_dot_product_attention(self.heads(q), self.heads(k), self.heads(v), attn_mask=allowed)
        x = x + self.out(a.transpose(-3, -2).flatten(-2))
        return x + self.ff(self.ln2(x))

    def step(self, x, kc, vc, valid):
        """x [B, d]; kc, vc [B, W-1, d] the earlier positions' keys and
        values (in any order); valid [B, W-1]. Returns (y [B, d], k [B, d],
        v [B, d])."""
        q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)
        K = torch.cat([kc.to(k.dtype), k[:, None]], 1)
        V = torch.cat([vc.to(v.dtype), v[:, None]], 1)
        m = torch.cat([valid, torch.ones_like(valid[:, :1])], 1)[:, None, None]
        a = F.scaled_dot_product_attention(self.heads(q[:, None]), self.heads(K), self.heads(V), attn_mask=m)
        x = x + self.out(a.transpose(-3, -2).flatten(-2)[:, 0])
        return x + self.ff(self.ln2(x)), k, v


class CausalPolicy(Encoders):
    def __init__(self, c: CausalConfig = CausalConfig()):
        super().__init__(c)
        d = c.d
        self.history_encoder = transformer(c, c.depth)  # the decision block
        self.choice = nn.Embedding(256, d)  # per Choice byte
        nn.init.normal_(self.choice.weight, std=c.pos_std)
        self.layers = nn.ModuleList(CausalLayer(c) for _ in range(c.causal_depth))
        self.pos = nn.Parameter(torch.randn(c.max_pos, d) * c.pos_std)
        self.out_norm = nn.LayerNorm(d)
        self.h_type = nn.Parameter(torch.randn(d) * c.pos_std)
        if c.state:
            self.weather = nn.Embedding(8, d)
            self.field_scalars = nn.Linear(3 + 2 * SIDE_CONDITIONS, d)
            self.type_emb = nn.Embedding(TYPES, d)
            self.active_scalars = nn.Linear(7 + 14 + STATE_FLAGS, d)
            self.lock_move = nn.Linear(d, d, bias=False)  # the disabled and wrapped moves
            self.mon_state = nn.Linear(5, d)
            self.state_type = nn.Parameter(torch.randn(STATE_TOKENS, d) * c.pos_std)
            self.register_buffer("cond_scale", torch.tensor([3, 5, 5, 5, 5, 2, 3] * 2, dtype=torch.float32),
                                 persistent=False)

    def run_core(self, x):
        """x [G, T, d] a trajectory's summaries per row (right-padded) ->
        the history's output at each position [G, T, d]."""
        T = x.shape[1]
        t = torch.arange(T, device=x.device)
        allowed = (t[None] <= t[:, None]) & (t[None] > t[:, None] - self.c.window)
        x = x + self.pos[t.clamp(max=self.c.max_pos - 1)]
        for layer in self.layers:
            x = layer(x, allowed)
        return self.out_norm(x)

    def embed_state(self, s):
        """s [B, STATE_FIELDS] int -> [B, STATE_TOKENS, d]."""
        s = s.long()
        B = s.shape[0]
        f = s[:, :FIELD_FIELDS].float()
        field = self.weather(s[:, 1].clamp(0, 7)) + self.field_scalars(
            torch.cat([f[:, :1] / 100, f[:, 2:3] / 5, f[:, 3:4], f[:, 4:] / self.cond_scale], -1))
        a = s[:, FIELD_FIELDS:FIELD_FIELDS + 2 * ACTIVE_FIELDS].view(B, 2, ACTIVE_FIELDS)
        bit = torch.arange(16, device=s.device)
        bits = torch.cat([(a[..., -2:-1] >> bit) & 1, (a[..., -1:] >> bit[:STATE_FLAGS - 16]) & 1], -1).float()
        scalars = torch.cat([a[..., 3:10].float() / 6, a[..., 16:30].float() / 6, bits], -1)
        act = (self.species(a[..., 0]) + self.type_emb(a[..., 1].clamp(0, TYPES - 1))
               + self.type_emb(a[..., 2].clamp(0, TYPES - 1)) + self.move(a[..., 10:14]).sum(-2)
               + self.lock_move(self.move(a[..., 14]) + self.move(a[..., 15])) + self.active_scalars(scalars))
        m = s[:, FIELD_FIELDS + 2 * ACTIVE_FIELDS:].view(B, 6, MON_FIELDS)
        hp, max_hp = m[..., 4].float(), m[..., 5].float()
        mons = (self.species(m[..., 2]) + self.status(m[..., 6] & 0xFF) + self.move(m[..., 7:11]).sum(-2)
                + self.mon_state(torch.stack([m[..., 0].float(), m[..., 1].float(), m[..., 3].float() / 100,
                                              hp / max_hp.clamp(min=1), (max_hp > 0).float()], -1)))
        return torch.cat([field[:, None], act, mons], 1) + self.state_type

    def decide(self, h, request, choices, n, state=None):
        """h [B, d] the history's output at this decision. Returns (logits
        [B, CHOICES], -inf past n; value logits [B, 3])."""
        B = h.shape[0]
        dev = h.device
        parts = [self.value_token.expand(B, 1, -1), (h.to(self.value_token.dtype) + self.h_type)[:, None],
                 self.embed_request(request)]
        if self.c.state:
            parts.append(self.embed_state(state))
        x = self.norm(self.history_encoder(torch.cat(parts, 1)))
        value = self.value_head(x[:, 0])
        req = x[:, 2:2 + REQUEST_TOKENS]
        moves, mons = req[:, 1:1 + ACTIVE_MOVES], req[:, 1 + ACTIVE_MOVES:]
        q = self.query(mons[:, 0])
        pool = torch.cat([torch.zeros_like(moves[:, :1]), moves, mons], 1)
        idx = targets(choices)
        target = pool.gather(1, idx[..., None].expand(-1, -1, pool.shape[-1]))
        k = self.key(target + self.choice(choices.long()))
        logits = torch.einsum("bd,bcd->bc", q, k) / self.c.d ** 0.5
        live = torch.arange(CHOICES, device=dev)[None] < n[:, None]
        return logits.masked_fill(~live, float("-inf")), value


def make_net(c: CausalConfig) -> CausalPolicy:
    return CausalPolicy(c)


def line_edge(n: int) -> int:
    """The padded line count for an update of n lines."""
    for e in LINE_EDGES:
        if n <= e:
            return e
    return max(n, 1)


def summarize_grouped(net, lines, lengths, request, out_dtype, min_rows=256):
    """Every update's summary [N, d]: lines [N, L, COLUMNS] (int, any
    device) padded to the longest, grouped by line count, each group padded
    to its edge (LINE_EDGES)."""
    N = lines.shape[0]
    dev = request.device
    out = torch.empty(N, net.c.d, device=dev, dtype=out_dtype)
    for rows in buckets(lengths, list(LINE_EDGES), min_rows):
        L = line_edge(int(lengths[rows].max()))
        x = lines[torch.from_numpy(rows).to(lines.device), :min(L, lines.shape[1])]
        if x.shape[1] < L:
            x = torch.cat([x, x.new_zeros(x.shape[0], L - x.shape[1], x.shape[2])], 1)
        r = torch.from_numpy(rows).to(dev)
        out[r] = net.summarize(x.to(dev, non_blocking=True), request[r]).to(out_dtype)
    return out


# ---------------------------------------------------------------- Learner


def upload(a, dev):
    """A numpy array or CPU tensor on `dev`, through pinned memory on CUDA
    (an asynchronous copy; a pageable one blocks the thread)."""
    t = a if torch.is_tensor(a) else torch.from_numpy(np.ascontiguousarray(a))
    return t.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else t


class DeviceData:
    """An iteration's buffer.Data (and its returns and advantages) on the
    device, uploaded once (2026-10-27: the learner's per-pass copies, CPU
    padding and .item() calls left the GPU idle most of the step). `src`,
    `ret` and `adv` are the objects it was built from."""

    def __init__(self, data, dev, ret=None, adv=None):
        self.src, self.ret_src, self.adv_src = data, ret, adv
        self.tokens = upload(data.tokens, dev)
        self.offsets = upload(data.offsets, dev)
        self.request = upload(data.request, dev)
        self.choices = upload(data.choices, dev)
        self.n = upload(data.n, dev)
        self.pick = upload(data.pick.astype(np.int64), dev)
        self.logp = upload(data.logp, dev)
        self.state = upload(data.state, dev) if data.state is not None else None
        self.ret = upload(ret, dev) if ret is not None else None
        self.adv = upload(adv, dev) if adv is not None else None


def learner_forward(net, dd, group, keep, dev, amp):
    """The learner's pass over trajectories `group` of `dd` (a DeviceData):
    every decision's summary, the history over each trajectory (its length
    padded to a multiple of 16), and the decision block on the kept
    decisions. The indices are built on the CPU and uploaded in one copy;
    the lines are gathered and padded on the device, grouped by line count
    as summarize_grouped's. Returns (ids [K] numpy, ids [K] on the device,
    logits [K, CHOICES], value logits [K, 3], choices [K, CHOICES], n [K])."""
    data = dd.src
    start, length = data.start[group], data.length[group]
    base = np.r_[0, np.cumsum(length)[:-1]]
    N = int(length.sum())
    ids = np.repeat(start - base, length) + np.arange(N)
    pos = np.arange(N) - np.repeat(base, length)
    row = np.repeat(np.arange(len(group)), length)
    k = np.flatnonzero(keep[ids])
    lengths = np.minimum(data.offsets[ids + 1] - data.offsets[ids], net.c.max_lines)
    groups = buckets(lengths, list(LINE_EDGES), 256)
    edges = [line_edge(int(lengths[g].max())) for g in groups]
    idx = upload(np.concatenate([ids, pos, row, k, *groups]).astype(np.int64), dev)
    ids_t, pos_t, row_t, k_t, order = idx.split([N, N, N, len(k), N])
    end = dd.offsets[ids_t + 1]
    count = (end - dd.offsets[ids_t]).clamp(max=net.c.max_lines)
    first = end - count  # each chunk's last max_lines lines, as pad_chunks
    request = dd.request[ids_t]
    out_dtype = torch.bfloat16 if dev.type == "cuda" and amp else torch.float32
    last = max(dd.tokens.shape[0] - 1, 0)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda" and amp):
        s = torch.empty(N, net.c.d, device=dev, dtype=out_dtype)
        a = 0
        for g, L in zip(groups, edges):
            r = order[a:a + len(g)]
            a += len(g)
            j = torch.arange(L, device=dev)
            x = dd.tokens[(first[r, None] + j).clamp(max=last)] * (j < count[r, None])[..., None]
            s[r] = net.summarize(x, request[r]).to(out_dtype)
        T = -(-int(length.max()) // 16) * 16
        x = torch.zeros(len(group), T, net.c.d, device=dev, dtype=s.dtype)
        x[row_t, pos_t] = s
        h = net.run_core(x)
        hk = h[row_t[k_t], pos_t[k_t]]
        kid = ids_t[k_t]
        choices, n = dd.choices[kid], dd.n[kid]
        logits, value = net.decide(hk, request[k_t], choices, n, dd.state[kid] if net.c.state else None)
    return ids[k], kid, logits, value, choices, n


# ---------------------------------------------------------------- Actor


class CausalActor:
    """Acting (2026-10-26): each layer's keys and values per (battle,
    player), a ring of the last window - 1 positions, so a decision runs its
    new update and one position of history.

    `graphs` (CUDA only): every step padded to fixed shapes (rows to a
    multiple of `bucket`, lines to the net's max_lines) and run as one
    compiled step with CUDA graphs (torch.compile's "reduce-overhead"); the
    cache writes stay outside it. Measured 2026-10-26 at 8192 battles: 130k
    decisions/s graphed, 78k eager. Padding rows read and write scratch
    slots past the real ones.

    A game's cache mixes the weights of the moments it was written; the
    learner recomputes everything."""

    def __init__(self, net: CausalPolicy, battles: int, device, dtype=torch.bfloat16, amp=True, graphs=False,
                 bucket=4096):
        self.net = net
        self.device = torch.device(device)
        self.dtype = dtype
        self.amp = amp and self.device.type == "cuda"
        self.graphs = graphs and self.device.type == "cuda"
        # a step has at most two decisions a battle
        self.bucket = min(bucket, -(-2 * battles // 256) * 256)
        c = net.c
        self.R = c.window - 1
        self.slots = battles * 2
        S = self.slots + (self.bucket if self.graphs else 0)  # scratch slots for padding rows
        cache = dtype if self.amp else torch.float32
        self.k = torch.zeros(c.causal_depth, S, self.R, c.d, device=self.device, dtype=cache)
        self.v = torch.zeros_like(self.k)
        self.t = torch.zeros(S, dtype=torch.long, device=self.device)
        self.game = torch.full((S,), -1, dtype=torch.long, device=self.device)
        if self.graphs:
            self.fn = torch.compile(self._step, mode="reduce-overhead", dynamic=False)

    def _step(self, lines, request, state, choices, n, t, kc, vc):
        """The net on one padded batch: (logits, value logits, new keys
        [layers, B, d], new values)."""
        net = self.net
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.amp):
            x = net.summarize(lines, request)
            x = x + net.pos[t.clamp(max=net.c.max_pos - 1)]
            valid = torch.arange(self.R, device=lines.device)[None] < t[:, None]
            ks, vs = [], []
            for l, layer in enumerate(net.layers):
                x, k, v = layer.step(x, kc[l], vc[l], valid)
                ks.append(k)
                vs.append(v)
            logits, value = net.decide(net.out_norm(x), request, choices, n, state)
        return logits.float(), value.float(), torch.stack(ks), torch.stack(vs)

    @torch.no_grad()
    def act(self, obs, greedy=False):
        """Returns (picks u8 [D] numpy, log-probs [D, CHOICES] f32, value
        logits [D, 3] f32), the tensors on the device."""
        D = len(obs["n"])
        dev, net = self.device, self.net
        if D == 0:
            return np.zeros(0, np.uint8), torch.zeros(0, CHOICES, device=dev), torch.zeros(0, 3, device=dev)
        to = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev, non_blocking=True)
        B = -(-D // self.bucket) * self.bucket if self.graphs else D
        pad = B - D
        key = obs["battle"].astype(np.int64) * 2 + obs["player"]
        game = obs["game"].astype(np.int64)
        if pad:
            key = np.r_[key, self.slots + np.arange(pad) % self.bucket]
            game = np.r_[game, np.zeros(pad, np.int64)]
        key, game = to(key), to(game)
        new = self.game[key] != game
        self.game[key] = game
        t = torch.where(new, 0, self.t[key])
        if pad:
            t[D:] = 0
        off = obs["offsets"]
        lengths = np.minimum(off[1:] - off[:-1], net.c.max_lines)
        chunks = pad_chunks(to(obs["tokens"]), to(off), net.c.max_lines)
        state = obs.get("state")

        def padded(a, fill=0):
            if not pad:
                return a
            out = np.full((B,) + a.shape[1:], fill, a.dtype)
            out[:D] = a
            return out

        request = to(padded(obs["request"]))
        choices = to(padded(obs["choices"]))
        n = to(padded(obs["n"], 2))
        st = to(padded(state)) if net.c.state else None
        if self.graphs:
            lines = torch.zeros(B, net.c.max_lines, chunks.shape[2], dtype=chunks.dtype, device=dev)
            lines[:D, :chunks.shape[1]] = chunks
            logits, value, k, v = self.fn(lines.to(dev, non_blocking=True), request, st, choices, n, t,
                                          self.k[:, key], self.v[:, key])
            logits, value = logits[:D].clone(), value[:D].clone()  # the graph's outputs are reused
        else:
            with torch.autocast(dev.type, dtype=self.dtype, enabled=self.amp):
                x = summarize_grouped(net, chunks, lengths, request, self.k.dtype)
                x = x + net.pos[t.clamp(max=net.c.max_pos - 1)]
                valid = torch.arange(self.R, device=dev)[None] < t[:, None]
                ks, vs = [], []
                for l, layer in enumerate(net.layers):
                    x, kl, vl = layer.step(x, self.k[l, key], self.v[l, key], valid)
                    ks.append(kl)
                    vs.append(vl)
                k, v = torch.stack(ks), torch.stack(vs)
                logits, value = net.decide(net.out_norm(x), request, choices, n, st)
            logits, value = logits.float(), value.float()
        slot = t % self.R
        self.k[:, key, slot] = k.to(self.k.dtype)
        self.v[:, key, slot] = v.to(self.v.dtype)
        self.t[key] = t + 1
        logp = torch.log_softmax(logits[:D], -1)
        picks = logp.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1)[:, 0]
        return picks.to(torch.uint8).cpu().numpy(), logp, value[:D]


def make_actor(net, battles, device, amp=True, graphs=False):
    return CausalActor(net, battles, device, amp=amp, graphs=graphs)


def check(seed=0):
    """Padding the lines doesn't change a summary; the history at a
    position doesn't depend on later ones; params at the default size."""
    from birch.nn import COLUMNS, KIND, REQUEST_FIELDS
    torch.manual_seed(seed)
    c = CausalConfig(d=32, heads=2, ff=64, field_d=8, line_ff=32, window=4)
    net = CausalPolicy(c).eval()
    with torch.no_grad():
        lines = torch.zeros(3, 5, COLUMNS, dtype=torch.int16)
        lines[:, :3, KIND] = torch.randint(1, 76, (3, 3), dtype=torch.int16)
        req = torch.randint(0, 3, (3, REQUEST_FIELDS), dtype=torch.int16)
        a = net.summarize(lines, req)
        b = net.summarize(torch.cat([lines, torch.zeros(3, 4, COLUMNS, dtype=torch.int16)], 1), req)
        worst = (a - b).abs().max().item()
        x = torch.randn(2, 9, c.d)
        y = x.clone()
        y[:, 6:] = torch.randn(2, 3, c.d)
        worst = max(worst, (net.run_core(x)[:, :6] - net.run_core(y)[:, :6]).abs().max().item())
    return worst, sum(p.numel() for p in CausalPolicy().parameters())


if __name__ == "__main__":
    worst, params = check()
    print(f"causal: padding and later positions change the outputs by at most {worst:.2e}; "
          f"{params / 1e6:.2f}M params at the default size")

"""The move net with a KV cache over the log (draft, 2026-10-23).

nn/move_net.py re-reads the last 256 log tokens at every decision, though a
decision adds about 5 (bench_server, random self-play). Here the log is
causal, so each log token is run through the trunk once and its keys and
values are kept:

  - a log token attends to the log tokens at most WINDOW - 1 before it (and
    itself), never to a request;
  - at a decision, the value token and the 11 request tokens attend to the
    last WINDOW log tokens' cached keys and values and to each other; their
    own keys and values are dropped afterwards;
  - log positions count from the game's start (learned, init std 0.1,
    clamped at MAX_POS - 1), so a cached token keeps its position.

Choices (Claude's, 2026-10-23, not the user's):
  - causal log, where the paper's encoder is bidirectional;
  - a sliding window of 256, the old net's context; the cache is then a
    ring of 256 per layer;
  - absolute positions from the game's start, not RoPE or relative ones.

Same fields, embeddings and heads as MoveNet. Because attention is causal
and windowed, extending the cache chunk by chunk gives the same outputs as
one pass over the whole log (check(): fp32, max error printed), which is
also how training would run a trajectory: one causal pass over the game's
log, with each decision's request tokens masked to their prefix.

When the weights change (a training iteration), every live game's cache is
stale: rebuild it with one pass over that game's log so far.
"""

import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # nn/
from move_net import ACTIVE_MOVES, CHOICES, COLUMNS, KIND, REQUEST_FIELDS, REQUEST_TOKENS, Config, MoveNet


@dataclass
class CachedConfig(Config):
    log_len: int = 256  # the attention window over the log
    max_pos: int = 2048  # log positions from the game's start


class Block(nn.Module):
    """A pre-LN encoder layer (same parameters as nn.TransformerEncoderLayer)
    that also returns its keys and values."""

    def __init__(self, c: Config):
        super().__init__()
        self.heads = c.heads
        self.ln1, self.ln2 = nn.LayerNorm(c.d), nn.LayerNorm(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d)
        self.out = nn.Linear(c.d, c.d)
        self.ff1, self.ff2 = nn.Linear(c.d, c.ff), nn.Linear(c.ff, c.d)

    def forward(self, x, past_k, past_v, allowed):
        """x [B, n, d]; past_k, past_v [B, h, T, dh]; allowed [B, n, T + n]
        bool. Returns (x, k, v) with this chunk's k, v [B, h, n, dh]."""
        B, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, torch.cat([past_k, k], 2), torch.cat([past_v, v], 2),
                                           attn_mask=allowed[:, None])
        x = x + self.out(a.transpose(1, 2).reshape(B, n, d))
        x = x + self.ff2(F.gelu(self.ff1(self.ln2(x))))
        return x, k, v


class Cache:
    """Per game: each layer's keys and values, each column's log position
    and whether it's a real token (pads are cached but never attended to)."""

    def __init__(self, net: "CachedMoveNet", B: int):
        c, dev = net.c, net.value_token.device
        self.window = c.log_len
        shape = (B, c.heads, 0, c.d // c.heads)
        self.k = [torch.zeros(shape, device=dev) for _ in range(c.depth)]
        self.v = [torch.zeros(shape, device=dev) for _ in range(c.depth)]
        self.pos = torch.zeros(B, 0, dtype=torch.long, device=dev)
        self.real = torch.zeros(B, 0, dtype=torch.bool, device=dev)
        self.next_pos = torch.zeros(B, dtype=torch.long, device=dev)

    def visible(self, at: torch.Tensor) -> torch.Tensor:
        """[B, n, T]: whether a token at log position `at` [B, n] sees each
        cached column."""
        p = self.pos[:, None]
        return self.real[:, None] & (p <= at[..., None]) & (p > at[..., None] - self.window)

    def trim(self):
        """Drop leading columns no later token can see."""
        dead = ~self.real | (self.pos < self.next_pos[:, None] - self.window)  # decide's sees next_pos - window
        keep = int((~dead).any(0).nonzero().min()) if (~dead).any() else self.pos.shape[1]
        self.k = [k[:, :, keep:] for k in self.k]
        self.v = [v[:, :, keep:] for v in self.v]
        self.pos, self.real = self.pos[:, keep:], self.real[:, keep:]


class CachedMoveNet(MoveNet):
    def __init__(self, c: CachedConfig = CachedConfig()):
        super().__init__(c)
        del self.trunk
        self.pos = nn.Parameter(torch.randn(c.max_pos, c.d) * c.pos_std)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.depth))

    def new_cache(self, B: int) -> Cache:
        return Cache(self, B)

    def extend(self, cache: Cache, t: torch.Tensor):
        """Appends a chunk of log tokens t [B, n, COLUMNS] (KIND 0 pads, which
        take no position) to the cache."""
        real = t[..., KIND] != 0
        at = cache.next_pos[:, None] + real.long().cumsum(1) - 1  # a pad shares its predecessor's
        x = self.embed_fields(t) + self.pos[at.clamp(0, self.c.max_pos - 1)]
        n = t.shape[1]
        own = real[:, None] & torch.ones(n, n, dtype=torch.bool, device=t.device).tril()
        own &= at[:, None] > at[..., None] - self.c.log_len
        allowed = torch.cat([cache.visible(at), own], 2)
        allowed |= torch.eye(allowed.shape[2], dtype=torch.bool, device=t.device)[-n:]  # a pad sees itself
        for i, b in enumerate(self.blocks):
            x, k, v = b(x, cache.k[i], cache.v[i], allowed)
            cache.k[i] = torch.cat([cache.k[i], k], 2)
            cache.v[i] = torch.cat([cache.v[i], v], 2)
        cache.pos = torch.cat([cache.pos, at], 1)
        cache.real = torch.cat([cache.real, real], 1)
        cache.next_pos = cache.next_pos + real.sum(1)
        cache.trim()

    def decide(self, cache: Cache, request: torch.Tensor, mask: torch.Tensor):
        """request [B, REQUEST_FIELDS], mask [B, CHOICES] bool. Returns
        (policy logits [B, CHOICES], masked; value logits [B, 3]). The cache
        is unchanged."""
        B = request.shape[0]
        x = torch.cat([self.value_token.expand(B, 1, -1), self.embed_request(request)], 1)
        n = x.shape[1]
        at = (cache.next_pos - 1)[:, None].expand(B, n)  # the latest log token
        allowed = torch.cat([cache.visible(at), torch.ones(B, n, n, dtype=torch.bool, device=x.device)], 2)
        for i, b in enumerate(self.blocks):
            x, _, _ = b(x, cache.k[i], cache.v[i], allowed)
        h = self.norm(x)
        value = self.value_head(h[:, 0])
        req = h[:, 1:]
        moves, mons = req[:, 1:1 + ACTIVE_MOVES], req[:, 1 + ACTIVE_MOVES:]
        q = self.query(mons[:, 0])
        k = self.key(torch.cat([moves, mons[:, 1:]], 1))
        logits = torch.einsum("bd,bcd->bc", q, k) / self.c.d ** 0.5
        return logits.masked_fill(~mask, float("-inf")), value


def random_chunk(B, n, g):
    t = torch.zeros(B, n, COLUMNS, dtype=torch.int16)
    t[..., KIND] = torch.randint(1, 76, (B, n), generator=g, dtype=torch.int16)
    t[..., 5] = torch.randint(0, 371, (B, n), generator=g, dtype=torch.int16)
    t[..., 12], t[..., 13] = 50, 100
    for b in range(B):  # left-pad each row to a different real length
        t[b, :int(torch.randint(0, n, (1,), generator=g))] = 0
    return t


def check(chunks=60, B=4, seed=0):
    """Chunk-by-chunk extension against one pass over the whole log so far,
    at every decision, past the window. Returns the max abs difference."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    net = CachedMoveNet().eval()
    cache, log, worst = net.new_cache(B), [], 0.0
    with torch.no_grad():
        for _ in range(chunks):
            t = random_chunk(B, 12, g)
            log.append(t)
            net.extend(cache, t)
            req = torch.randint(0, 4, (B, REQUEST_FIELDS), generator=g, dtype=torch.int16)
            mask = torch.ones(B, CHOICES, dtype=torch.bool)
            fresh = net.new_cache(B)
            net.extend(fresh, torch.cat(log, 1))
            (l1, v1), (l2, v2) = net.decide(cache, req, mask), net.decide(fresh, req, mask)
            worst = max(worst, (l1 - l2).abs().max().item(), (v1 - v2).abs().max().item())
    return worst, int(cache.next_pos.min())


if __name__ == "__main__":
    worst, tokens = check()
    print(f"incremental vs one pass: max abs diff {worst:.2e} over {tokens}+ log tokens per row")

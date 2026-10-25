"""The matchup net (draft, 2026-10-25): P(team A beats team B) for team
building later (the user's). Exp3 stays the run's setup network
(nn/teams.py); this net trains on the same games and feeds nothing back yet.

    M(A, B) = g(A, B) - g(B, A),   P(A beats B) = sigmoid(M(A, B)),

so M is antisymmetric by construction and M(A, A) = 0: a team is even
against itself (the user's skew form x(A).y(B) - x(B).y(A) replaced by
attention, Claude's recommendation, accepted). Trained by BCE on s =
(result + 1) / 2, a tie 1/2. Win/loss alone is the baseline; auxiliary
targets are paused (the user's).

The input is the pool's sets as birch_env's `team_sets` (src/env.hpp's
encode_set). Claude's choices, not the user's:
  - a token per Pokémon: the sum of embeddings of the species, the moves
    (summed, so their order doesn't matter; Hidden Power typed), item,
    ability, nature and gender, a linear over the IVs / 31, EVs / 255,
    stats / 500, level / 100 and happiness / 255, and a lead embedding on
    slot 0 (the lead is fixed in Gen 3; slots 1-5 are a set);
  - `self_depth` layers of self-attention within a team, then
    `cross_depth` layers in which each token attends to both teams' tokens,
    a learned own / foe embedding added to the keys. Own and foe are
    relative to the query's team, so the layers are equivariant to swapping
    the teams, and one pass gives both g(A, B) and g(B, A);
  - g = MLP([mean(A's tokens), mean(B's tokens)]).
The training recipe is Ataraxos's setup network's (paper S3.3, the user's):
the games that ended in the iteration, no window; 5 epochs in batches of
1024; Adam, LR 5e-5, grad norm clip 0.5; an EMA 0.999 updated after each
iteration; from iteration 0.
"""

import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from history_net import encoder  # noqa: E402
from move_net import ABILITIES_N, ITEMS_N, MOVES_N, SPECIES_N  # noqa: E402

# src/env.hpp's SetField
SPECIES, MOVES, ITEM, ABILITY, NATURE, LEVEL, GENDER, HAPPINESS, IVS, EVS, STATS = 0, 1, 5, 6, 7, 8, 9, 10, 11, 17, 23
SET_FIELDS = 29
NATURES_N, GENDERS_N = 25, 3
NUMERIC = 20  # IVs, EVs, stats, level, happiness


@dataclass
class MatchupConfig:
    d: int = 384
    heads: int = 8
    ff: int = 1536
    self_depth: int = 6
    cross_depth: int = 4


SIZES = {
    "default": MatchupConfig(),  # the user's, 2026-10-25
    # for smoke tests on a CPU
    "tiny": MatchupConfig(d=32, heads=4, ff=64, self_depth=1, cross_depth=1),
}


class SetEmbed(nn.Module):
    """[..., 6, SET_FIELDS] int sets -> [..., 6, d] tokens."""

    def __init__(self, c: MatchupConfig):
        super().__init__()
        d = c.d
        self.species = nn.Embedding(SPECIES_N, d)
        self.move = nn.Embedding(MOVES_N, d, padding_idx=0)
        self.item = nn.Embedding(ITEMS_N, d)
        self.ability = nn.Embedding(ABILITIES_N, d)
        self.nature = nn.Embedding(NATURES_N, d)
        self.gender = nn.Embedding(GENDERS_N, d)
        self.numeric = nn.Linear(NUMERIC, d)
        self.lead = nn.Parameter(torch.randn(d))  # as an embedding row
        self.norm = nn.LayerNorm(d)
        scale = torch.tensor([31.0] * 6 + [255.0] * 6 + [500.0] * 6 + [100.0, 255.0])
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, sets):
        s = sets.long()
        num = torch.cat([s[..., IVS:STATS + 6], s[..., LEVEL:LEVEL + 1], s[..., HAPPINESS:HAPPINESS + 1]], -1)
        x = (self.species(s[..., SPECIES]) + self.move(s[..., MOVES:MOVES + 4]).sum(-2) + self.item(s[..., ITEM])
             + self.ability(s[..., ABILITY]) + self.nature(s[..., NATURE]) + self.gender(s[..., GENDER])
             + self.numeric(num.float() / self.scale))
        return self.norm(torch.cat([x[..., :1, :] + self.lead, x[..., 1:, :]], -2))


class CrossLayer(nn.Module):
    """Pre-LN: each token attends to its own team's tokens and the foe's,
    with an own / foe embedding on the keys, then a feedforward."""

    def __init__(self, c: MatchupConfig):
        super().__init__()
        self.ln_q = nn.LayerNorm(c.d)
        self.ln_kv = nn.LayerNorm(c.d)
        self.side = nn.Parameter(torch.randn(2, c.d) * 0.02)  # own, foe
        self.attn = nn.MultiheadAttention(c.d, c.heads, batch_first=True)
        self.ln_ff = nn.LayerNorm(c.d)
        self.ff = nn.Sequential(nn.Linear(c.d, c.ff), nn.GELU(), nn.Linear(c.ff, c.d))

    def forward(self, x, y, pad_x, pad_y):
        """x, y [N, 6, d]: the query's team and the foe's; pad [N, 6]."""
        kv = self.ln_kv(torch.cat([x, y], 1))
        kv = kv + torch.cat([self.side[0].expand_as(x), self.side[1].expand_as(y)], 1)
        h = x + self.attn(self.ln_q(x), kv, kv, key_padding_mask=torch.cat([pad_x, pad_y], 1),
                          need_weights=False)[0]
        return h + self.ff(self.ln_ff(h))


class MatchupNet(nn.Module):
    def __init__(self, c: MatchupConfig = MatchupConfig()):
        super().__init__()
        self.c = c
        self.embed = SetEmbed(c)
        self.self_enc = encoder(c, c.self_depth)
        self.cross = nn.ModuleList(CrossLayer(c) for _ in range(c.cross_depth))
        self.norm = nn.LayerNorm(c.d)
        self.g = nn.Sequential(nn.Linear(2 * c.d, c.ff), nn.GELU(), nn.Linear(c.ff, 1))

    def encode(self, sets):
        """[T, 6, SET_FIELDS] -> each team's tokens [T, 6, d] (within-team
        context only) and padding [T, 6]."""
        pad = sets[..., SPECIES] == 0
        return self.self_enc(self.embed(sets), src_key_padding_mask=pad), pad

    def forward(self, sets, a, b):
        """M(A, B) [N] for teams a, b [N] (indices into sets [T, 6,
        SET_FIELDS]). Each distinct team is self-encoded once."""
        used, inv = torch.unique(torch.cat([a, b]), return_inverse=True)
        tok, pad = self.encode(sets[used])
        n = len(a)
        x, px = tok[inv], pad[inv]  # [2N]: A's then B's
        py = px.roll(n, 0)  # each one's foe's, as x.roll(n, 0) is its tokens
        for layer in self.cross:
            x = layer(x, x.roll(n, 0), px, py)
        x = self.norm(x)
        keep = (~px).unsqueeze(-1).to(x.dtype)
        pooled = (x * keep).sum(1) / keep.sum(1)
        pa, pb = pooled[:n], pooled[n:]
        return (self.g(torch.cat([pa, pb], -1)) - self.g(torch.cat([pb, pa], -1)))[:, 0]


class Matchup:
    """The matchup net's learner: its own Adam and EMA, trained once an
    iteration on the games that ended in it."""

    def __init__(self, size: str, sets: np.ndarray, device, epochs=5, batch=1024, lr=5e-5, clip=0.5,
                 ema_decay=0.999, amp=True):
        self.size, self.dev = size, torch.device(device)
        self.epochs, self.batch, self.clip, self.ema_decay = epochs, batch, clip, ema_decay
        self.amp = amp and self.dev.type == "cuda"
        self.sets = torch.from_numpy(np.ascontiguousarray(sets)).to(self.dev)
        self.net = MatchupNet(SIZES[size]).to(self.dev)
        self.ema = MatchupNet(SIZES[size]).to(self.dev).eval()
        self.ema.load_state_dict(self.net.state_dict())
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=lr)

    def logits(self, net, a, b):
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.amp):
            return net(self.sets, a, b).float()

    @torch.no_grad()
    def predict(self, a, b, ema=True):
        """P(A beats B) for pool indices a, b (arrays of one length)."""
        net = self.ema if ema else self.net
        a = torch.as_tensor(np.ascontiguousarray(a), dtype=torch.long, device=self.dev)
        b = torch.as_tensor(np.ascontiguousarray(b), dtype=torch.long, device=self.dev)
        out = [torch.sigmoid(self.logits(net, a[i:i + self.batch], b[i:i + self.batch]))
               for i in range(0, len(a), self.batch)]
        return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.float32)

    def train(self, team: np.ndarray, result: np.ndarray, rng) -> dict:
        """The iteration's ended games: team i32 [E, 2] (P1's, P2's pool
        index), result [E] P1's (1, 0, -1). The `before` stats are the
        weights' loss on these games before they're trained on: fresh games,
        so a held-out score (mostly pairs already seen, though)."""
        if len(result) == 0:
            return {}
        a = torch.from_numpy(team[:, 0].astype(np.int64)).to(self.dev)
        b = torch.from_numpy(team[:, 1].astype(np.int64)).to(self.dev)
        s = torch.from_numpy((result.astype(np.float32) + 1) / 2).to(self.dev)
        stats = {"matchup/games": len(s)}
        with torch.no_grad():
            for name, net in (("net", self.net), ("ema", self.ema)):
                net.eval()
                p = torch.cat([torch.sigmoid(self.logits(net, a[i:i + self.batch], b[i:i + self.batch]))
                               for i in range(0, len(s), self.batch)])
                stats[f"matchup/before_{name}_loss"] = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), s).item()
                stats[f"matchup/before_{name}_brier"] = ((p - s) ** 2).mean().item()
        stats["matchup/p1_score"] = s.mean().item()
        self.net.train()
        losses, norms, steps = 0.0, 0.0, 0
        for _ in range(self.epochs):
            order = torch.from_numpy(rng.permutation(len(s))).to(self.dev)
            for i in range(0, len(s), self.batch):
                idx = order[i:i + self.batch]
                loss = F.binary_cross_entropy_with_logits(self.logits(self.net, a[idx], b[idx]), s[idx])
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                norms += torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.clip).item()
                self.optim.step()
                losses += loss.item()
                steps += 1
        with torch.no_grad():
            for e, p in zip(self.ema.parameters(), self.net.parameters()):
                e.mul_(self.ema_decay).add_(p.detach(), alpha=1 - self.ema_decay)
        stats.update({"matchup/train_loss": losses / steps, "matchup/grad_norm": norms / steps,
                      "matchup/steps": steps})
        return stats

    def state(self) -> dict:
        return dict(size=self.size, net=self.net.state_dict(), ema=self.ema.state_dict(),
                    optim=self.optim.state_dict())

    def load(self, state: dict):
        if state["size"] != self.size:
            raise ValueError(f"matchup checkpoint is size {state['size']!r}, not {self.size!r}")
        self.net.load_state_dict(state["net"])
        self.ema.load_state_dict(state["ema"])
        self.optim.load_state_dict(state["optim"])

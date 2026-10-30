"""The line and update encoders (draft, 2026-10-23), shared by the causal
net (nn/causal_net.py), which supplies the history and the decision block.
The HistoryNet's own history encoder (run D) was removed 2026-10-30.

The user's (2026-10-23):
  1. a log line (src/tokens.hpp's Token) becomes one vector by an MLP over
     its fields;
  2. an update is the chunk of log lines between one of a side's decisions
     and the next; the UpdateEncoder reads its lines (positions within the
     chunk) and a summary token, both ways, and the summary token's output
     is the update's summary;
  3. one summary token per update;
  2a. (2026-10-23) each player reads their own split log, as at test time,
     not the omniscient one; the two views differ only in the HP lines
     (hp/max becomes percent/100) and the foe's `[silent]` Pressure line,
     so a line both views share is embedded once. The UpdateEncoder's
     input starts with fixed embeddings: a request-kind token (move,
     forceSwitch or wait) and the request that ends the update (MoveNet's
     11 request tokens), then the lines;

Claude's choices, not the user's: each field is embedded by MoveNet's tables
(shared with the request), cut to field_d by a per-slot linear, concatenated
and passed through an MLP; the UpdateEncoder is 2 layers at the trunk's
width; at most `max_lines` lines per update.
"""

import sys
from dataclasses import dataclass

import torch
import torch.nn as nn

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from move_net import (ABILITY, ABILITY2, ACTOR, BYTE, COLUMNS, HP, ITEM, KIND, MAX_HP, MOVE, MOVE2, NUM, OTHER,
                      REQUEST_FIELDS, SPECIES, STATUS, SUB, SUB2, Config, MoveNet)

SLOTS = 14  # COLUMNS, with HP and MAX_HP as one slot


@dataclass
class HistoryConfig(Config):
    field_d: int = 64
    update_depth: int = 2
    max_lines: int = 64


def encoder(c: Config, depth: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(c.d, c.heads, c.ff, dropout=0.0, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class LineEncoder(nn.Module):
    """A log line's field embeddings -> one vector: each cut to field_d by
    its slot's linear, concatenated, then an MLP."""

    def __init__(self, c: HistoryConfig):
        super().__init__()
        self.slot = nn.ModuleList(nn.Linear(c.d, c.field_d, bias=False) for _ in range(SLOTS))
        self.mlp = nn.Sequential(nn.Linear(SLOTS * c.field_d, c.ff), nn.GELU(), nn.Linear(c.ff, c.d),
                                 nn.LayerNorm(c.d))

    def forward(self, fields):
        return self.mlp(torch.cat([s(f) for s, f in zip(self.slot, fields)], -1))


class UpdateEncoder(nn.Module):
    """An update's prefix (the request-kind token and the request tokens)
    and line vectors (positions added) -> its summary: the summary token's
    output, attending both ways."""

    def __init__(self, c: HistoryConfig):
        super().__init__()
        self.summary_token = nn.Parameter(torch.randn(c.d) * c.pos_std)
        self.encoder = encoder(c, c.update_depth)
        self.norm = nn.LayerNorm(c.d)

    def forward(self, prefix, x, pad):
        """prefix [B, k, d] (never padded), x [B, n, d], pad [B, n] bool.
        Returns [B, d]."""
        B, k = prefix.shape[:2]
        x = torch.cat([self.summary_token.expand(B, 1, -1), prefix, x], 1)
        pad = torch.cat([torch.zeros(B, 1 + k, dtype=torch.bool, device=x.device), pad], 1)
        return self.norm(self.encoder(x, src_key_padding_mask=pad)[:, 0])


class HistoryNet(MoveNet):
    """LineEncoder -> UpdateEncoder, and `history_encoder`, the layers the
    causal net's decision block runs."""

    def __init__(self, c: HistoryConfig = HistoryConfig()):
        super().__init__(c)
        del self.trunk, self.pos
        d = c.d
        self.line_encoder = LineEncoder(c)
        self.line_pos = nn.Parameter(torch.randn(c.max_lines, d) * c.pos_std)
        self.update_encoder = UpdateEncoder(c)
        self.request_kind = nn.Embedding(3, d)  # RequestData::Kind: move, forceSwitch, wait
        self.history_encoder = encoder(c, c.depth)

    def embed_lines(self, t: torch.Tensor) -> torch.Tensor:
        """t [B, n, COLUMNS] int -> [B, n, d], one vector per log line."""
        t = t.long()
        max_hp = t[..., MAX_HP].float()
        hp = self.hp(torch.stack([t[..., HP].float() / max_hp.clamp(min=1), (max_hp > 0).float()], -1))
        fields = [self.kind(t[..., KIND]), self.sub(t[..., SUB]), self.sub2(t[..., SUB2]),
                  self.ident(t[..., ACTOR]), self.other(t[..., OTHER]),
                  self.move(t[..., MOVE]), self.move(t[..., MOVE2]), self.species(t[..., SPECIES]),
                  self.item(t[..., ITEM]), self.ability(t[..., ABILITY]), self.ability(t[..., ABILITY2]),
                  self.num(t[..., NUM].clamp(0, BYTE - 1)), hp, self.status(t[..., STATUS] & 0xFF)]
        return self.line_encoder(fields)

    def summarize(self, t: torch.Tensor, request: torch.Tensor, lines: torch.Tensor = None) -> torch.Tensor:
        """One update's lines t [B, n, COLUMNS], right-padded with KIND 0
        (n may be 0), and the request [B, REQUEST_FIELDS] that ends it.
        `lines` is embed_lines(t) if the caller already has it: the two
        players' views of an update share most lines, so a driver embeds
        each distinct line once and gathers. Returns its summary [B, d]."""
        n = t.shape[1]
        if lines is None:
            lines = self.embed_lines(t)
        prefix = torch.cat([self.request_kind(request[:, :1].long()), self.embed_request(request)], 1)
        return self.update_encoder(prefix, lines + self.line_pos[:n], t[..., KIND] == 0)


def check(B=3, seed=0):
    """Padding doesn't change a summary: the same updates with extra padded
    lines. Returns the max abs difference."""
    torch.manual_seed(seed)
    net = HistoryNet().eval()

    def lines(n, real):
        t = torch.zeros(B, n, COLUMNS, dtype=torch.int16)
        for b in range(B):
            t[b, :real[b], KIND] = torch.randint(1, 76, (int(real[b]),), dtype=torch.int16)
            t[b, :real[b], MOVE] = torch.randint(0, 371, (int(real[b]),), dtype=torch.int16)
            t[b, :real[b], MAX_HP] = 100
        return t

    with torch.no_grad():
        real = torch.tensor([3, 0, 7])
        tight = lines(7, real)
        loose = torch.cat([tight, torch.zeros(B, 5, COLUMNS, dtype=torch.int16)], 1)
        req = torch.randint(0, 3, (B, REQUEST_FIELDS), dtype=torch.int16)
        a, b = net.summarize(tight, req), net.summarize(loose, req)
        worst = (a - b).abs().max().item()
        shared = net.summarize(loose, req, net.embed_lines(loose))
        worst = max(worst, (b - shared).abs().max().item())
    return worst


if __name__ == "__main__":
    print(f"padding changes a summary by at most {check():.2e}")

"""What every architecture shares (draft, 2026-10-23): the embedding
tables, the request's tokens, the line and update encoders, the value and
policy heads, and the choice helpers.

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
     forceSwitch or wait) and the request that ends the update (the 11
     request tokens), then the lines.

Claude's choices, not the user's: each field is embedded by the tables
(shared with the request), cut to field_d by a per-slot linear, concatenated
and passed through an MLP; the UpdateEncoder is 2 layers at the trunk's
width; at most `max_lines` lines per update.

Choices are hoenn Choice bytes (type in bits 0-1, slot above), up to
CHOICES, in the env's order. The logit of choice c is q . k_c / sqrt(d):
  - q from the active Pokémon's request token (side slot 1, listed first);
  - k_c = key(E[c's byte] + target), E a learned embedding per Choice byte
    (the user's, 2026-10-23: learned "move 3", "switch 2" tokens), the
    target what c points to: move slot i's request token for move(i), side
    slot s's for swap(s), nothing for move(0) (Struggle, the only move(0)
    that reaches the net). `targets` gives the index.

The value head is W/D/L logits, (loss, draw, win), as python/rl/buffer.py
reads them.

Parameter names and their order are the checkpoints' (cs2b's anchors load
by name, optimizer state by order): an architecture registers its own
modules after Encoders'.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from birch.nn import (ABILITY, ABILITY2, ACTIVE_MOVES, ACTOR, COLUMNS, HP, ITEM, KIND, MAX_HP, MOVE, MOVE2, MOVE_FIELDS,
                      NUM, OTHER, POKEMON_FIELDS, REQUEST_FIELDS, REQUEST_HEADER, REQUEST_TOKENS, SIDE, SPECIES, STATUS,
                      SUB, SUB2)

# Embedding table sizes, pinned (2026-10-23; hoenn's enum counts are at most
# these): a checkpoint's shapes.
ARG_TYPES = 76
SPECIES_N = 390
MOVES_N = 371
ITEMS_N = 75
ABILITIES_N = 78
IDENTS = 17  # 1 + (side << 3 | position)
BYTE = 256  # SUB, SUB2, NUM (clamped), STATUS, gender
SLOTS = 14  # COLUMNS, with HP and MAX_HP as one slot


@dataclass
class Config:
    d: int = 384
    depth: int = 8
    heads: int = 8
    ff: int = 1536
    pos_std: float = 0.1
    field_d: int = 64
    line_ff: int = 1536
    update_depth: int = 2
    max_lines: int = 64


def transformer(c: Config, depth: int) -> nn.TransformerEncoder:
    """Pre-LN, GELU, no dropout, at the config's width."""
    layer = nn.TransformerEncoderLayer(c.d, c.heads, c.ff, dropout=0.0, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class LineEncoder(nn.Module):
    """A log line's field embeddings -> one vector: each cut to field_d by
    its slot's linear, concatenated, then an MLP."""

    def __init__(self, c: Config):
        super().__init__()
        self.slot = nn.ModuleList(nn.Linear(c.d, c.field_d, bias=False) for _ in range(SLOTS))
        self.mlp = nn.Sequential(nn.Linear(SLOTS * c.field_d, c.line_ff), nn.GELU(), nn.Linear(c.line_ff, c.d),
                                 nn.LayerNorm(c.d))

    def forward(self, fields):
        return self.mlp(torch.cat([s(f) for s, f in zip(self.slot, fields)], -1))


class UpdateEncoder(nn.Module):
    """An update's prefix (the request-kind token and the request tokens)
    and line vectors (positions added) -> its summary: the summary token's
    output, attending both ways."""

    def __init__(self, c: Config):
        super().__init__()
        self.summary_token = nn.Parameter(torch.randn(c.d) * c.pos_std)
        self.encoder = transformer(c, c.update_depth)
        self.norm = nn.LayerNorm(c.d)

    def forward(self, prefix, x, pad):
        """prefix [B, k, d] (never padded), x [B, n, d], pad [B, n] bool.
        Returns [B, d]."""
        B, k = prefix.shape[:2]
        x = torch.cat([self.summary_token.expand(B, 1, -1), prefix, x], 1)
        pad = torch.cat([torch.zeros(B, 1 + k, dtype=torch.bool, device=x.device), pad], 1)
        return self.norm(self.encoder(x, src_key_padding_mask=pad)[:, 0])


class Encoders(nn.Module):
    """The tables, the request's tokens, the heads, and the line and update
    encoders. An architecture subclasses it and adds what reads the
    summaries and the request."""

    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        d = c.d
        # Tables shared between columns of the same domain.
        self.kind = nn.Embedding(ARG_TYPES, d)
        self.sub = nn.Embedding(BYTE, d)
        self.sub2 = nn.Embedding(BYTE, d)
        self.ident = nn.Embedding(IDENTS, d)
        self.other = nn.Embedding(IDENTS, d)  # a target is not an actor
        self.move = nn.Embedding(MOVES_N, d)
        self.species = nn.Embedding(SPECIES_N, d)
        self.item = nn.Embedding(ITEMS_N, d)
        self.ability = nn.Embedding(ABILITIES_N, d)
        self.num = nn.Embedding(BYTE, d)
        self.status = nn.Embedding(BYTE, d)
        self.hp = nn.Linear(2, d)  # (fraction, present)

        # Request tokens: a type embedding each, plus their fields.
        self.req_type = nn.Parameter(torch.randn(REQUEST_TOKENS, d) * c.pos_std)
        self.header = nn.Linear(REQUEST_HEADER, d)
        self.move_scalars = nn.Linear(3, d)  # pp / maxpp, maxpp / 64, disabled
        self.mon_scalars = nn.Linear(4 + 5, d)  # level, hp frac, active, gender's absence, 5 stats
        self.gender = nn.Embedding(4, d)

        self.value_token = nn.Parameter(torch.randn(d) * c.pos_std)
        self.norm = nn.LayerNorm(d)
        self.value_head = nn.Linear(d, 3)  # (loss, draw, win)
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)

        self.line_encoder = LineEncoder(c)
        self.line_pos = nn.Parameter(torch.randn(c.max_lines, d) * c.pos_std)
        self.update_encoder = UpdateEncoder(c)
        self.request_kind = nn.Embedding(3, d)  # RequestData::Kind: move, forceSwitch, wait

    def embed_request(self, q: torch.Tensor) -> torch.Tensor:
        """q: [B, REQUEST_FIELDS] int. Returns [B, REQUEST_TOKENS, d]: the
        header, the 4 active moves, the 6 Pokémon of the side."""
        q = q.long()
        B = q.shape[0]
        H = REQUEST_HEADER
        header = self.header(q[:, :H].float().clamp(0, 8))[:, None]
        m = q[:, H:H + ACTIVE_MOVES * MOVE_FIELDS].view(B, ACTIVE_MOVES, MOVE_FIELDS)
        pp, maxpp = m[..., 1].float(), m[..., 2].float()
        moves = self.move(m[..., 0]) + self.move_scalars(
            torch.stack([pp / maxpp.clamp(min=1), maxpp / 64, m[..., 3].float()], -1))
        s = q[:, H + ACTIVE_MOVES * MOVE_FIELDS:].view(B, SIDE, POKEMON_FIELDS)
        stats = s[..., 7:12].float() / 512
        scalars = torch.cat([
            torch.stack([s[..., 1].float() / 100, s[..., 3].float() / s[..., 4].float().clamp(min=1),
                         s[..., 6].float(), (s[..., 0] == 0).float()], -1),
            stats], -1)
        mons = (self.species(s[..., 0]) + self.gender(s[..., 2].clamp(0, 3)) + self.status(s[..., 5] & 0xFF)
                + self.move(s[..., 12:16]).sum(-2)  # the moveset is a set
                + self.ability(s[..., 20]) + self.item(s[..., 21]) + self.mon_scalars(scalars))
        return torch.cat([header, moves, mons], 1) + self.req_type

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


def targets(choices: torch.Tensor) -> torch.Tensor:
    """Choice bytes [B, C] -> the index of each one's target in
    cat(nothing, 4 moves, 6 side slots): move(i) -> i (0 for Struggle),
    swap(s) -> 4 + s."""
    kind, slot = choices & 3, (choices >> 2).long()
    return torch.where(kind == 2, ACTIVE_MOVES + slot, slot)


def pad_chunks(tokens: torch.Tensor, offsets: torch.Tensor, max_lines: int) -> torch.Tensor:
    """The env's flat tokens [T, COLUMNS] and offsets [D + 1] (same device) -> [D, l,
    COLUMNS], right-padded with zeros (KIND 0), each chunk cut to its last
    max_lines lines; l is the longest kept, at least 1."""
    D = offsets.numel() - 1
    lengths = (offsets[1:] - offsets[:-1]).clamp(max=max_lines)
    l = max(1, int(lengths.max())) if D else 1
    dev = tokens.device  # on the GPU when the tokens are: the CPU's padding left it idle in search
    out = torch.zeros(D, l, tokens.shape[-1], dtype=tokens.dtype, device=dev)
    if D == 0 or tokens.numel() == 0:
        return out
    row = torch.repeat_interleave(torch.arange(D, device=dev), lengths)
    first = offsets[1:] - lengths  # the first kept line of each chunk
    col = torch.arange(row.numel(), device=dev) - torch.repeat_interleave(torch.cumsum(lengths, 0) - lengths, lengths)
    out[row, col] = tokens[first[row] + col]
    return out


def buckets(cnt: np.ndarray, edges, min_rows: int) -> list:
    """Rows [D] grouped by history length (2026-10-26), so each group pads
    the history to its own longest: sorted by `cnt`, cut after each edge (a
    group holds counts up to its edge, the last everything above), a group
    under `min_rows` rows joined to the next longer one (the longest to the
    one before). No edges: one group of every row."""
    order = np.argsort(cnt, kind="stable")
    if not len(edges):
        return [order]
    bounds = [0]
    for c in [*np.searchsorted(cnt[order], edges, side="right"), len(order)]:
        if c - bounds[-1] >= max(1, min_rows):
            bounds.append(int(c))
    if bounds[-1] < len(order):
        if len(bounds) > 1:
            bounds[-1] = len(order)
        else:
            bounds.append(len(order))
    return [order[a:b] for a, b in zip(bounds, bounds[1:])]


def check(B=3, seed=0):
    """pad_chunks keeps each chunk's last max_lines lines, right-padded;
    padding doesn't change a summary. Returns the max abs difference."""
    tok = torch.arange(20, dtype=torch.int16)[:, None].expand(-1, COLUMNS).contiguous()
    out = pad_chunks(tok, torch.tensor([0, 3, 3, 20]), 5)
    assert out.shape == (3, 5, COLUMNS)
    assert out[0, :3, 0].tolist() == [0, 1, 2] and (out[1] == 0).all()
    assert out[2, :, 0].tolist() == [15, 16, 17, 18, 19]

    torch.manual_seed(seed)
    net = Encoders(Config(d=32, heads=2, ff=64, field_d=8, line_ff=32)).eval()

    def lines(n, real):
        t = torch.zeros(B, n, COLUMNS, dtype=torch.int16)
        for b in range(B):
            t[b, :real[b], KIND] = torch.randint(1, ARG_TYPES, (int(real[b]),), dtype=torch.int16)
            t[b, :real[b], MOVE] = torch.randint(0, MOVES_N, (int(real[b]),), dtype=torch.int16)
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
    print(f"encoders: pad_chunks ok; padding changes a summary by at most {check():.2e}")

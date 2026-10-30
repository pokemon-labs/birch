"""The Ataraxos move network (draft, 2026-10-23), for Gen 3 singles.

Ataraxos's move net (arXiv 2511.07312, Table S10 and Extended Data Fig. 1):
an encoder-only pre-LN transformer, depth 8, width 384, 8 heads,
feedforward 1536, 14.7M parameters; learned absolute positional embeddings
(init std 0.1); one extra token for the value, a categorical W/L/D head;
the policy a key-query product over (from, to) squares.

Here the board's squares are replaced by:
  - the last LOG_LEN tokens of the player's log (src/tokens.hpp's Token, one
    per protocol message), right-aligned (left-padded with KIND 0) so the last row is the latest;
  - the request (src/tokens.hpp's encode, REQUEST_FIELDS int16s) as 11
    tokens: a header, the 4 active moves, the 6 Pokémon of the side;
  - the value token.
The policy is a key-query product: the query from the active Pokémon's
token, a key per choice from that move's token (choices 0-3) or that bench
Pokémon's token (choices 4-8, side slots 1-5). Mapping hoenn's Choice to
these 9 slots is the caller's.

No modelling, no engineered features: the inputs are the tokens as is.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# src/tokens.hpp's Column
KIND, SUB, SUB2, ACTOR, OTHER, MOVE, MOVE2, SPECIES, ITEM, ABILITY, ABILITY2, NUM, HP, MAX_HP, STATUS = range(15)
COLUMNS = 15

# hoenn's enum sizes (last + 1, 2026-10-23)
ARG_TYPES = 76
SPECIES_N = 390
MOVES_N = 371
ITEMS_N = 75
ABILITIES_N = 78
IDENTS = 17  # 1 + (side << 3 | position)
BYTE = 256  # SUB, SUB2, NUM (clamped), STATUS, gender

# src/tokens.hpp's request layout
HEADER = 9
ACTIVE_MOVES, MOVE_FIELDS = 4, 4
SIDE, POKEMON_FIELDS = 6, 23
REQUEST_FIELDS = HEADER + ACTIVE_MOVES * MOVE_FIELDS + SIDE * POKEMON_FIELDS
REQUEST_TOKENS = 1 + ACTIVE_MOVES + SIDE
CHOICES = 9  # hoenn's MAX_CHOICES: 4 moves, 5 switches


@dataclass
class Config:
    log_len: int = 256
    d: int = 384
    depth: int = 8
    heads: int = 8
    ff: int = 1536
    pos_std: float = 0.1


class MoveNet(nn.Module):
    def __init__(self, c: Config = Config()):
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
        self.header = nn.Linear(HEADER, d)
        self.move_scalars = nn.Linear(3, d)  # pp / maxpp, maxpp / 64, disabled
        self.mon_scalars = nn.Linear(4 + 5, d)  # level, hp frac, active, gender's absence, 5 stats
        self.gender = nn.Embedding(4, d)

        self.pos = nn.Parameter(torch.randn(c.log_len, d) * c.pos_std)
        self.value_token = nn.Parameter(torch.randn(d) * c.pos_std)

        layer = nn.TransformerEncoderLayer(d, c.heads, c.ff, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, c.depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.value_head = nn.Linear(d, 3)  # (loss, draw, win), as birch/rl/buffer.py reads it
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)

    def embed_log(self, t: torch.Tensor) -> torch.Tensor:
        """t: [B, L, COLUMNS] int, KIND 0 (ArgType::None) for padding."""
        return self.embed_fields(t) + self.pos

    def embed_fields(self, t: torch.Tensor) -> torch.Tensor:
        """A log token's fields, without its position."""
        t = t.long()
        x = (self.kind(t[..., KIND]) + self.sub(t[..., SUB]) + self.sub2(t[..., SUB2])
             + self.ident(t[..., ACTOR]) + self.other(t[..., OTHER])
             + self.move(t[..., MOVE]) + self.move(t[..., MOVE2])
             + self.species(t[..., SPECIES]) + self.item(t[..., ITEM])
             + self.ability(t[..., ABILITY]) + self.ability(t[..., ABILITY2])
             + self.num(t[..., NUM].clamp(0, BYTE - 1)) + self.status(t[..., STATUS] & 0xFF))
        max_hp = t[..., MAX_HP].float()
        present = (max_hp > 0).float()
        frac = t[..., HP].float() / max_hp.clamp(min=1)
        return x + self.hp(torch.stack([frac, present], -1))

    def embed_request(self, q: torch.Tensor) -> torch.Tensor:
        """q: [B, REQUEST_FIELDS] int. Returns [B, REQUEST_TOKENS, d]."""
        q = q.long()
        B = q.shape[0]
        header = self.header(q[:, :HEADER].float().clamp(0, 8))[:, None]
        m = q[:, HEADER:HEADER + ACTIVE_MOVES * MOVE_FIELDS].view(B, ACTIVE_MOVES, MOVE_FIELDS)
        pp, maxpp = m[..., 1].float(), m[..., 2].float()
        moves = self.move(m[..., 0]) + self.move_scalars(
            torch.stack([pp / maxpp.clamp(min=1), maxpp / 64, m[..., 3].float()], -1))
        s = q[:, HEADER + ACTIVE_MOVES * MOVE_FIELDS:].view(B, SIDE, POKEMON_FIELDS)
        stats = s[..., 7:12].float() / 512
        scalars = torch.cat([
            torch.stack([s[..., 1].float() / 100, s[..., 3].float() / s[..., 4].float().clamp(min=1),
                         s[..., 6].float(), (s[..., 0] == 0).float()], -1),
            stats], -1)
        mons = (self.species(s[..., 0]) + self.gender(s[..., 2].clamp(0, 3)) + self.status(s[..., 5] & 0xFF)
                + self.move(s[..., 12:16]).sum(-2)  # the moveset is a set
                + self.ability(s[..., 20]) + self.item(s[..., 21]) + self.mon_scalars(scalars))
        return torch.cat([header, moves, mons], 1) + self.req_type

    def forward(self, log: torch.Tensor, request: torch.Tensor, mask: torch.Tensor):
        """log [B, L, COLUMNS], request [B, REQUEST_FIELDS], mask [B, CHOICES] bool.
        Returns (policy logits [B, CHOICES], masked; value logits [B, 3])."""
        B = log.shape[0]
        x = torch.cat([self.value_token.expand(B, 1, -1), self.embed_request(request), self.embed_log(log)], 1)
        pad = torch.cat([torch.zeros(B, 1 + REQUEST_TOKENS, dtype=torch.bool, device=log.device),
                         log[..., KIND] == 0], 1)
        h = self.norm(self.trunk(x, src_key_padding_mask=pad))
        value = self.value_head(h[:, 0])
        req = h[:, 1:1 + REQUEST_TOKENS]
        moves, mons = req[:, 1:1 + ACTIVE_MOVES], req[:, 1 + ACTIVE_MOVES:]
        # The request lists the active Pokémon first (side slot 0).
        q = self.query(mons[:, 0])
        k = self.key(torch.cat([moves, mons[:, 1:]], 1))
        logits = torch.einsum("bd,bcd->bc", q, k) / self.c.d ** 0.5
        return logits.masked_fill(~mask, float("-inf")), value


def loss_terms(logits, value, action, outcome):
    """The pieces of Ataraxos's loss that need only the net (the PPO and KL
    terms need the data policy and the magnet; see docs/ataraxos-context.md)."""
    logp = F.log_softmax(logits, -1).gather(-1, action[:, None])[:, 0]
    return logp, F.cross_entropy(value, outcome)

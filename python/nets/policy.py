"""The policy's shared pieces (draft, 2026-10-23): Policy, the HistoryNet's
encoders plus the choice embedding that python/nets/causal_net.py's decision block
keys its choices with, and the size registry (filled by causal_net).

A decision's choices are hoenn Choice bytes (type in bits 0-1, slot above),
up to 9, in the env's order. The logit of choice c is q . k_c / sqrt(d):
  - q from the active Pokémon's request token (side slot 1, listed first);
  - k_c = key(E[c's byte] + target), E a learned embedding per Choice byte
    (the user's, 2026-10-23: learned "move 3", "switch 2" tokens), the
    target the decision block's output for what c points to: move slot i's
    request token for move(i), side slot s's for swap(s), nothing for
    move(0) (Struggle, the only move(0) that reaches the net).
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from birch.nets.history_net import HistoryConfig, HistoryNet
from birch.nets.move_net import ACTIVE_MOVES

CHOICES = 9  # hoenn's MAX_CHOICES


@dataclass
class PolicyConfig(HistoryConfig):
    pass


SIZES = {}  # python/nets/causal_net.py's: "cs", "cs2", "cs_tiny"


def targets(choices: torch.Tensor) -> torch.Tensor:
    """Choice bytes [B, C] -> the index of each one's target in
    cat(nothing, 4 moves, 6 side slots): move(i) -> i (0 for Struggle),
    swap(s) -> 4 + s."""
    kind, slot = choices & 3, (choices >> 2).long()
    return torch.where(kind == 2, ACTIVE_MOVES + slot, slot)


class Policy(HistoryNet):
    def __init__(self, c: PolicyConfig = PolicyConfig()):
        super().__init__(c)
        self.choice = nn.Embedding(256, c.d)
        nn.init.normal_(self.choice.weight, std=c.pos_std)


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


def check():
    """pad_chunks keeps each chunk's last max_lines lines, right-padded."""
    from birch.nets.move_net import COLUMNS
    tok = torch.arange(20, dtype=torch.int16)[:, None].expand(-1, COLUMNS).contiguous()
    out = pad_chunks(tok, torch.tensor([0, 3, 3, 20]), 5)
    assert out.shape == (3, 5, COLUMNS)
    assert out[0, :3, 0].tolist() == [0, 1, 2] and (out[1] == 0).all()
    assert out[2, :, 0].tolist() == [15, 16, 17, 18, 19]


if __name__ == "__main__":
    check()
    print("policy: pad_chunks ok")

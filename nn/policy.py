"""The policy and value net (draft, 2026-10-23): the HistoryNet with a head
over the env's choices (src/env.hpp, nn/birch_env.cpp).

A decision's choices are hoenn Choice bytes (type in bits 0-1, slot above),
up to 9, in the env's order. The logit of choice c is q . k_c / sqrt(d):
  - q from the active Pokémon's request token (side slot 1, listed first);
  - k_c = key(E[c's byte] + target), E a learned embedding per Choice byte
    (the user's, 2026-10-23: learned "move 3", "switch 2" tokens), the
    target the HistoryEncoder's output for what c points to: move slot i's
    request token for move(i), side slot s's for swap(s), nothing for
    move(0) (Struggle, the only move(0) that reaches the net).
Value: one logit, P(win) with a tie worth 1/2, from the value token (the
user's, 2026-10-23: ties are rare in Pokémon, so BCE on one logit replaces
the paper's categorical (loss, tie, win)).

One update for the net is one decision: the player's tokens since they last
chose and the request that asks for this choice. Its summary is computed
once (`summarize`) and kept per game; `forward` reads the latest
max_updates summaries, the current one last.
"""

import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from history_net import HistoryConfig, HistoryNet  # noqa: E402
from move_net import ACTIVE_MOVES, KIND, REQUEST_TOKENS  # noqa: E402

CHOICES = 9  # hoenn's MAX_CHOICES


@dataclass
class PolicyConfig(HistoryConfig):
    pass


SIZES = {
    "default": PolicyConfig(),
    # for smoke tests on a CPU
    "tiny": PolicyConfig(d=64, depth=2, heads=4, ff=128, field_d=16, update_depth=1),
}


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
        self.value_head = nn.Linear(c.d, 1)

    def forward(self, summaries, count, request, choices, n, latest=None):
        """summaries [B, U, d] (left-padded, the current decision's last),
        count [B] the real ones, request [B, REQUEST_FIELDS], choices [B,
        CHOICES] Choice bytes, n [B] how many are real, latest [B, l,
        COLUMNS] this decision's lines (if raw_latest). Returns (logits [B,
        CHOICES], -inf past n; value logit [B])."""
        B, U = summaries.shape[:2]
        dev = summaries.device
        real = torch.arange(U, device=dev)[None] >= U - count[:, None]
        h = summaries + self.update_pos[self.c.max_updates - U:]
        parts = [self.value_token.expand(B, 1, -1), self.embed_request(request), h]
        pads = [torch.zeros(B, 1 + REQUEST_TOKENS, dtype=torch.bool, device=dev), ~real]
        if self.c.raw_latest:
            l = latest.shape[1]
            parts.append(self.embed_lines(latest) + self.line_pos[:l] + self.raw_type)
            pads.append(latest[..., KIND] == 0)
        h = self.norm(self.history_encoder(torch.cat(parts, 1), src_key_padding_mask=torch.cat(pads, 1)))
        value = self.value_head(h[:, 0])[:, 0]
        req = h[:, 1:1 + REQUEST_TOKENS]
        moves, mons = req[:, 1:1 + ACTIVE_MOVES], req[:, 1 + ACTIVE_MOVES:]
        q = self.query(mons[:, 0])
        pool = torch.cat([torch.zeros_like(moves[:, :1]), moves, mons], 1)
        idx = targets(choices)
        target = pool.gather(1, idx[..., None].expand(-1, -1, pool.shape[-1]))
        k = self.key(target + self.choice(choices.long()))
        logits = torch.einsum("bd,bcd->bc", q, k) / self.c.d ** 0.5
        live = torch.arange(CHOICES, device=dev)[None] < n[:, None]
        return logits.masked_fill(~live, float("-inf")), value


def pad_chunks(tokens: torch.Tensor, offsets: torch.Tensor, max_lines: int) -> torch.Tensor:
    """The env's flat tokens [T, COLUMNS] and offsets [D + 1] -> [D, l,
    COLUMNS], right-padded with zeros (KIND 0), each chunk cut to its last
    max_lines lines; l is the longest kept, at least 1."""
    D = offsets.numel() - 1
    lengths = (offsets[1:] - offsets[:-1]).clamp(max=max_lines)
    l = max(1, int(lengths.max())) if D else 1
    out = torch.zeros(D, l, tokens.shape[-1], dtype=tokens.dtype)
    if D == 0 or tokens.numel() == 0:
        return out
    row = torch.repeat_interleave(torch.arange(D), lengths)
    first = offsets[1:] - lengths  # the first kept line of each chunk
    col = torch.arange(row.numel()) - torch.repeat_interleave(torch.cumsum(lengths, 0) - lengths, lengths)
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


def check(seed=0):
    """Padding the history or the lines doesn't change the outputs; the
    logits follow the choices (permuting them permutes the logits)."""
    torch.manual_seed(seed)
    c = PolicyConfig(d=64, depth=2, heads=4, ff=128, field_d=16, update_depth=1, max_updates=16)
    net = Policy(c).eval()
    B = 3
    from move_net import COLUMNS, REQUEST_FIELDS
    with torch.no_grad():
        lines = torch.zeros(B, 4, COLUMNS, dtype=torch.int16)
        lines[:, :3, KIND] = torch.randint(1, 76, (B, 3), dtype=torch.int16)
        req = torch.randint(0, 3, (B, REQUEST_FIELDS), dtype=torch.int16)
        count = torch.tensor([1, 3, 2])
        summaries = torch.randn(B, 3, c.d)
        choices = torch.tensor([[1 << 2 | 1, 2 << 2 | 1, 3 << 2 | 2, 0, 0, 0, 0, 0, 0]] * B, dtype=torch.uint8)
        n = torch.tensor([3, 3, 2])
        a, va = net(summaries, count, req, choices, n, lines)
        wide = torch.cat([torch.randn(B, 2, c.d), summaries], 1)
        loose = torch.cat([lines, torch.zeros(B, 3, COLUMNS, dtype=torch.int16)], 1)
        b, vb = net(wide, count, req, choices, n, loose)
        worst = max((a - b).nan_to_num(0).abs().max().item(), (va - vb).abs().max().item())
        perm = torch.tensor([2, 0, 1, 3, 4, 5, 6, 7, 8])
        p, _ = net(summaries, count, req, choices[:, perm], n, lines)
        assert torch.equal(torch.isinf(a), torch.isinf(b))
        worst = max(worst, (p[0, :3] - a[0, perm[:3]]).abs().max().item())
        tok = torch.arange(20, dtype=torch.int16)[:, None].expand(-1, COLUMNS).contiguous()
        out = pad_chunks(tok, torch.tensor([0, 3, 3, 20]), 5)
        assert out.shape == (3, 5, COLUMNS)
        assert out[0, :3, 0].tolist() == [0, 1, 2] and (out[1] == 0).all()
        assert out[2, :, 0].tolist() == [15, 16, 17, 18, 19]
    return worst


if __name__ == "__main__":
    worst = check()
    print(f"policy: padding and choice order change the outputs by at most {worst:.2e}")
    print(f"{sum(p.numel() for p in Policy().parameters()) / 1e6:.2f}M params at the default size")

"""Self-play trajectories (draft, 2026-10-23), stored per game.

Each player's game is one trajectory: its decisions in order, then the
game's result. An iteration trains on the games that ended during it (the
user's, 2026-10-23: iterate until K games end); a game still going carries
over, so its early decisions came from older weights, which the ratio clip
and the KL to the data policy are for.

The store is columnar: each step's decisions are appended as arrays, and a
trajectory is a list of global decision ids. `take` gathers the finished
trajectories and compacts the store to the open ones.
"""

from dataclasses import dataclass

import numpy as np
import torch

COLUMNS_SAVED = ("request", "choices", "n", "pick", "logp", "value")


@dataclass
class Data:
    """Finished trajectories, each contiguous: trajectory g is decisions
    start[g] : start[g] + length[g]."""
    tokens: np.ndarray    # [T, COLUMNS], each decision's chunk (at most max_lines)
    offsets: np.ndarray   # [N + 1]
    request: np.ndarray   # [N, REQUEST_FIELDS]
    choices: np.ndarray   # [N, CHOICES]
    n: np.ndarray         # [N]
    pick: np.ndarray      # [N]
    logp: np.ndarray      # [N, CHOICES] the data policy's
    value: np.ndarray     # [N, 3] the data policy's value logits
    start: np.ndarray     # [G]
    length: np.ndarray    # [G]
    reward: np.ndarray    # [G] the player's: 1, 0, -1


class Buffer:
    def __init__(self, max_lines: int):
        self.max_lines = max_lines
        self.parts = []          # per step: dict of arrays
        self.size = 0            # decisions stored
        self.open = {}           # (battle, player) -> (game, [ids])
        self.done = []           # (ids, reward)

    def end(self, obs):
        """Closes the games that ended in this env call. Call before `add`."""
        for b, g, r in zip(obs["end_battle"].tolist(), obs["end_game"].tolist(), obs["end_result"].tolist()):
            for p, sign in ((0, 1), (1, -1)):
                t = self.open.pop((b, p), None)
                if t is not None and t[0] == g and t[1]:
                    self.done.append((t[1], sign * r))

    def add(self, obs, pick, logp, value):
        D = len(obs["n"])
        if D == 0:
            return
        off = obs["offsets"]
        lengths = np.minimum(off[1:] - off[:-1], self.max_lines)
        first = off[1:] - lengths
        idx = np.repeat(first - np.r_[0, np.cumsum(lengths)[:-1]], lengths) + np.arange(lengths.sum())
        self.parts.append(dict(
            tokens=obs["tokens"][idx], lengths=lengths, request=obs["request"], choices=obs["choices"],
            n=obs["n"], pick=pick, logp=logp.cpu().numpy(), value=value.cpu().numpy()))
        ids = range(self.size, self.size + D)
        for i, b, p, g in zip(ids, obs["battle"].tolist(), obs["player"].tolist(), obs["game"].tolist()):
            t = self.open.get((b, p))
            if t is None or t[0] != g:
                t = (g, [])
                self.open[(b, p)] = t
            t[1].append(i)
        self.size += D

    def games(self) -> int:
        """Finished games (two trajectories each) not yet taken."""
        return len(self.done) // 2

    def _columns(self):
        cat = {k: np.concatenate([p[k] for p in self.parts]) for k in self.parts[0]}
        cat["offsets"] = np.r_[0, np.cumsum(cat.pop("lengths"))].astype(np.int64)
        return cat

    @staticmethod
    def _gather(cat, ids):
        off = cat["offsets"]
        lengths = off[ids + 1] - off[ids]
        idx = np.repeat(off[ids] - np.r_[0, np.cumsum(lengths)[:-1]], lengths) + np.arange(lengths.sum())
        out = {k: cat[k][ids] for k in COLUMNS_SAVED}
        out["tokens"] = cat["tokens"][idx]
        out["lengths"] = lengths
        return out

    def take(self) -> Data:
        """The finished trajectories; the store keeps only the open ones."""
        cat = self._columns()
        ids = np.array([i for t, _ in self.done for i in t], dtype=np.int64)
        length = np.array([len(t) for t, _ in self.done], dtype=np.int64)
        reward = np.array([r for _, r in self.done], dtype=np.int64)
        g = self._gather(cat, ids)
        data = Data(tokens=g["tokens"], offsets=np.r_[0, np.cumsum(g["lengths"])].astype(np.int64),
                    request=g["request"], choices=g["choices"], n=g["n"], pick=g["pick"], logp=g["logp"],
                    value=g["value"], start=np.r_[0, np.cumsum(length)[:-1]].astype(np.int64),
                    length=length, reward=reward)
        # Compact: renumber the open trajectories' decisions from 0.
        keep = np.array([i for _, t in self.open.values() for i in t], dtype=np.int64)
        if len(keep):
            k = self._gather(cat, keep)
            self.parts = [dict(tokens=k["tokens"], lengths=k["lengths"],
                               **{c: k[c] for c in COLUMNS_SAVED})]
            new = {old: j for j, old in enumerate(keep.tolist())}
            self.open = {key: (game, [new[i] for i in t]) for key, (game, t) in self.open.items()}
        else:
            self.parts = []
        self.size = len(keep)
        self.done = []
        return data


OUTCOMES = torch.tensor([-1.0, 0.0, 1.0])


@torch.no_grad()
def returns_and_advantages(data: Data, td_lambda: float, gae_lambda: float):
    """Stratego's buffer.process_data, per trajectory: rewards terminal only,
    gamma 1. A step's target is the next step's value distribution, or the
    one-hot result at the last step; returns are TD(td_lambda) over value
    distributions, advantages GAE(gae_lambda) over their means. Returns
    (returns [N, 3], advantages [N])."""
    G, T = len(data.length), int(data.length.max())
    N = len(data.n)
    pos = np.arange(N) - np.repeat(data.start, data.length)
    row = np.repeat(np.arange(G), data.length)
    V = torch.zeros(G, T + 1, 3)
    V[row, pos] = torch.softmax(torch.from_numpy(data.value), -1)
    V[torch.arange(G), torch.from_numpy(data.length)] = torch.nn.functional.one_hot(
        torch.from_numpy(data.reward + 1), 3).float()
    valid = torch.zeros(G, T, dtype=torch.bool)
    valid[row, pos] = True
    delta = (V[:, 1:] - V[:, :-1]) * valid[..., None]  # [G, T, 3]
    sdelta = delta @ OUTCOMES
    ret = torch.zeros(G, T, 3)
    adv = torch.zeros(G, T)
    acc, sacc = torch.zeros(G, 3), torch.zeros(G)
    for t in range(T - 1, -1, -1):
        acc = delta[:, t] + td_lambda * acc * valid[:, t + 1:t + 2].float() if t + 1 < T else delta[:, t]
        sacc = sdelta[:, t] + gae_lambda * sacc * valid[:, t + 1].float() if t + 1 < T else sdelta[:, t]
        ret[:, t] = acc
        adv[:, t] = sacc
    ret = ret + V[:, :-1]
    return ret[row, pos], adv[row, pos]


def minibatches(data: Data, keep: np.ndarray, size: int, rng):
    """Shuffled groups of whole trajectories, each with about `size` kept
    decisions. Yields arrays of trajectory indices."""
    kept = np.add.reduceat(keep.astype(np.int64), data.start) if len(data.start) else np.zeros(0)
    group, count = [], 0
    for g in rng.permutation(len(data.length)):
        if kept[g] == 0:
            continue
        group.append(g)
        count += kept[g]
        if count >= size:
            yield np.array(group)
            group, count = [], 0
    if group:
        yield np.array(group)

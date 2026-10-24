"""Acting on the env's decisions (draft, 2026-10-23): a per-(battle, player)
cache of update summaries on the device, so each decision encodes only its
new chunk; and the anchors' evaluation.

A game's summaries come from the weights of the moment they were computed,
so within one game they can mix weights; the learner recomputes them all.
"""

import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from policy import CHOICES, Policy, pad_chunks  # noqa: E402


def to(x, device):
    return torch.from_numpy(np.ascontiguousarray(x)).to(device, non_blocking=True)


def subset(obs, rows):
    """The decisions `rows` (a numpy index) of an env output, ends dropped."""
    off = obs["offsets"]
    lengths = off[rows + 1] - off[rows]
    idx = np.repeat(off[rows] - np.cumsum(np.r_[0, lengths[:-1]]), lengths) + np.arange(lengths.sum())
    out = {k: obs[k][rows] for k in ("battle", "game", "player", "request", "choices", "n")}
    out["tokens"] = obs["tokens"][idx]
    out["offsets"] = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    return out


class Actor:
    def __init__(self, net: Policy, battles: int, device, dtype=torch.bfloat16, amp=True):
        """`amp`: autocast to `dtype` on CUDA (CPU always runs float32)."""
        self.net = net
        self.device = torch.device(device)
        self.dtype = dtype
        self.amp = amp and self.device.type == "cuda"
        c = net.c
        self.M = c.max_updates
        self.cache = torch.zeros(battles * 2, self.M, c.d, device=self.device)
        self.count = torch.zeros(battles * 2, dtype=torch.long, device=self.device)
        self.game = torch.full((battles * 2,), -1, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def act(self, obs, greedy=False):
        """Returns (picks u8 [D] numpy, log-probs [D, CHOICES] f32, value
        logits [D] f32), the tensors on the device."""
        D = len(obs["n"])
        if D == 0:
            z = torch.zeros(0, CHOICES, device=self.device)
            return np.zeros(0, np.uint8), z, torch.zeros(0, device=self.device)
        dev = self.device
        key = to(obs["battle"].astype(np.int64) * 2 + obs["player"], dev)
        game = to(obs["game"].astype(np.int64), dev)
        new = self.game[key] != game
        self.count[key] = torch.where(new, 0, self.count[key])
        self.game[key] = game
        lines = pad_chunks(torch.from_numpy(obs["tokens"]), torch.from_numpy(obs["offsets"]),
                           self.net.c.max_lines).to(dev)
        request = to(obs["request"], dev)
        choices = to(obs["choices"], dev)
        n = to(obs["n"], dev)
        with torch.autocast(dev.type, dtype=self.dtype, enabled=self.amp):
            s = self.net.summarize(lines, request)
            self.cache[key, self.count[key] % self.M] = s.float()
            self.count[key] += 1
            cnt = self.count[key].clamp(max=self.M)
            U = int(cnt.max())
            idx = (self.count[key][:, None] - U + torch.arange(U, device=dev)) % self.M
            hist = self.cache[key[:, None], idx]
            logits, value = self.net(hist, cnt, request, choices, n, lines)
        logp = torch.log_softmax(logits.float(), -1)
        picks = logp.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1)[:, 0]
        return picks.to(torch.uint8).cpu().numpy(), logp, value.float()


def random_picks(obs, rng):
    return (rng.random(len(obs["n"])) * obs["n"]).astype(np.uint8)


def evaluate(env_factory, net, opponent, battles, device, seed, max_steps=100_000):
    """`net` against `opponent` (a Policy, or None for random play): `net`
    plays P1 in the even battles and P2 in the odd ones, and each battle's
    first game counts, so long games aren't undercounted. Returns `net`'s
    (wins, ties, losses)."""
    env = env_factory(battles)
    ours = Actor(net, battles, device)
    theirs = Actor(opponent, battles, device) if opponent is not None else None
    rng = np.random.default_rng(seed)
    result = np.full(battles, -2, dtype=np.int64)  # net's: 1 win, 0 tie, -1 loss
    obs = env.reset()
    for _ in range(max_steps):
        mine = (obs["battle"] % 2) == obs["player"]
        picks = np.zeros(len(obs["n"]), np.uint8)
        for rows, actor in ((np.flatnonzero(mine), ours), (np.flatnonzero(~mine), theirs)):
            if len(rows) == 0:
                continue
            sub = subset(obs, rows)
            picks[rows] = actor.act(sub)[0] if actor is not None else random_picks(sub, rng)
        obs = env.step(picks)
        for b, g, r in zip(obs["end_battle"], obs["end_game"], obs["end_result"]):
            if g == 0:
                result[b] = r if b % 2 == 0 else -r
        if (result != -2).all():
            break
    done = result[result != -2]
    return int((done == 1).sum()), int((done == 0).sum()), int((done == -1).sum())

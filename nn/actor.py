"""Acting on the env's decisions (draft, 2026-10-23): a per-(battle, player)
cache of update summaries on the device, so each decision encodes only its
new chunk. Evaluation is nn/agents.py's.

A game's summaries come from the weights of the moment they were computed,
so within one game they can mix weights; the learner recomputes them all.
"""

import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from policy import CHOICES, Policy, buckets, pad_chunks  # noqa: E402


def to(x, device):
    return torch.from_numpy(np.ascontiguousarray(x)).to(device, non_blocking=True)


def subset(obs, rows):
    """The decisions `rows` (a numpy index) of an env output, ends dropped."""
    off = obs["offsets"]
    lengths = off[rows + 1] - off[rows]
    idx = np.repeat(off[rows] - np.cumsum(np.r_[0, lengths[:-1]]), lengths) + np.arange(lengths.sum())
    out = {k: obs[k][rows] for k in ("battle", "game", "player", "request", "choices", "n", "state") if k in obs}
    out["tokens"] = obs["tokens"][idx]
    out["offsets"] = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    return out


class Actor:
    def __init__(self, net: Policy, battles: int, device, dtype=torch.bfloat16, amp=True,
                 hist_edges=(16, 48, 128), hist_min_rows=64, window=0):
        """`amp`: autocast to `dtype` on CUDA (CPU always runs float32).
        `hist_edges`, `hist_min_rows`: the history's padding groups
        (policy.buckets). `window`: the latest summaries a decision sees
        (0: max_updates)."""
        self.net = net
        self.device = torch.device(device)
        self.dtype = dtype
        self.amp = amp and self.device.type == "cuda"
        c = net.c
        self.M = c.max_updates
        self.cache = torch.zeros(battles * 2, self.M, c.d, device=self.device)
        self.count = torch.zeros(battles * 2, dtype=torch.long, device=self.device)
        self.game = torch.full((battles * 2,), -1, dtype=torch.long, device=self.device)
        self.edges, self.min_rows = list(hist_edges), hist_min_rows
        self.window = min(self.M, window or self.M)
        # history slots: real summaries, run (grouped), and one group's
        self.hist = np.zeros(3, np.int64)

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
            cnt = self.count[key].clamp(max=self.window)
            c = cnt.cpu().numpy()
            logits = torch.empty(D, CHOICES, device=dev)
            value = torch.empty(D, device=dev)
            slots = 0
            for rows in buckets(c, self.edges, self.min_rows):
                U = int(c[rows].max())
                r = torch.from_numpy(rows).to(dev)
                kr = key[r]
                idx = (self.count[kr][:, None] - U + torch.arange(U, device=dev)) % self.M
                hist = self.cache[kr[:, None], idx]
                lg, v = self.net(hist, cnt[r], request[r], choices[r], n[r], lines[r])
                logits[r], value[r] = lg.float(), v.float()  # bf16 under autocast
                slots += len(rows) * U
            self.hist += (c.sum(), slots, D * c.max())
        logp = torch.log_softmax(logits.float(), -1)
        picks = logp.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1)[:, 0]
        return picks.to(torch.uint8).cpu().numpy(), logp, value.float()

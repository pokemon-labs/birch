"""Checks the data path of nn/train.py, in float32:

    ~/oak/.venv/bin/python nn/test_train.py [--device cuda] [--amp] [--games N] [--max_updates M] [TEAM_FILE ...]

On CUDA it runs float32 too (actor and learner with amp off), so the check
stays exact. `--amp` turns bf16 autocast on and only reports the gaps, for
measuring bf16's error against float32; it asserts nothing about them.

- the learner, on the stored trajectories, gives every decision the
  log-probs and value the actor gave it (the summary cache, its wrap past
  max_updates, game resets, chunk truncation, the buffer's bookkeeping and
  its compaction across takes; a decision filed under the wrong game or out
  of order would see a different history);
- returns and advantages match a plain loop per trajectory, also with
  trajectories truncated (at_cap "bootstrap": the last target is the last
  value);
- the magnets are distributions over the legal choices.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import birch_env  # noqa: E402
from actor import Actor  # noqa: E402
from buffer import Buffer, returns_and_advantages  # noqa: E402
from policy import CHOICES, PolicyConfig  # noqa: E402
import train  # noqa: E402


def plain_returns(data, td_lambda, gae_lambda):
    out_r, out_a = [], []
    truncated = data.truncated if data.truncated is not None else np.zeros(len(data.length), bool)
    for s, l, r, u in zip(data.start, data.length, data.reward, truncated):
        v = torch.sigmoid(torch.from_numpy(data.value[s:s + l]).double()).numpy()
        target = np.r_[v[1:], v[-1] if u else (r + 1) / 2]
        delta = target - v
        ret, adv = np.zeros(l), np.zeros(l)
        acc, sacc = 0.0, 0.0
        for t in range(l - 1, -1, -1):
            acc = delta[t] + td_lambda * acc
            sacc = 2 * delta[t] + gae_lambda * sacc
            ret[t], adv[t] = acc + v[t], sacc
        out_r.append(ret)
        out_a.append(adv)
    return np.concatenate(out_r), np.concatenate(out_a)


def accumulation_gap(learner, data, ret, adv, rng):
    """One pass over a group of trajectories against micro-batches of it
    (train.split), a random half of the decisions kept: the largest gap
    between the two gradients, relative to the one pass's largest entry."""
    keep = rng.random(len(data.n)) < 0.5
    group = rng.permutation(len(data.length))[:16]
    micros = train.split(data, group, keep, 5)
    assert len(micros) > 1
    kept = np.add.reduceat(keep.astype(np.int64), data.start)
    assert sorted(np.concatenate(micros).tolist()) == sorted(g for g in group.tolist() if kept[g])
    grads = []
    for parts in ([group], micros):
        learner.gradients(data, parts, keep, ret, adv, 0.05)
        grads.append(torch.cat([p.grad.flatten() for p in learner.net.parameters() if p.grad is not None]))
    learner.optim.zero_grad(set_to_none=True)
    assert grads[0].shape == grads[1].shape
    return ((grads[0] - grads[1]).abs().max() / grads[0].abs().max()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--battles", type=int, default=32)
    ap.add_argument("--max_updates", type=int, default=8)
    ap.add_argument("--max_lines", type=int, default=6)
    ap.add_argument("--takes", type=int, default=3)
    # small, so the history groups (policy.buckets) are exercised
    ap.add_argument("--hist_edges", default="2,5")
    ap.add_argument("--hist_min_rows", type=int, default=4)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("teams", nargs="*")
    args = ap.parse_args()
    torch.manual_seed(0)
    train.SIZES["test"] = PolicyConfig(d=32, depth=2, heads=4, ff=64, field_d=8, update_depth=1,
                                       max_updates=args.max_updates, max_lines=args.max_lines)
    cfg = train.Config(size="test", device=args.device, battles=args.battles, teams=args.teams, amp=args.amp,
                       hist_edges=args.hist_edges, hist_min_rows=args.hist_min_rows, window=args.window)
    learner = train.Learner(cfg)
    learner.net.eval()
    env = birch_env.SelfPlay(args.battles, 3, teams=args.teams, max_turns=100, threads=4)
    actor = Actor(learner.net, args.battles, args.device, amp=args.amp,
                  hist_edges=train.hist_edges(cfg), hist_min_rows=args.hist_min_rows,
                  window=args.window)
    buffer = Buffer(learner.net.c.max_lines)
    obs = env.reset()
    worst_p = worst_v = worst_g = 0.0
    total = 0
    for take in range(args.takes):
        while buffer.games() < args.games:
            picks, logp, value = actor.act(obs)
            buffer.add(obs, picks, logp, value)
            obs = env.step(picks)
            buffer.end(obs)
        data = buffer.take()
        assert (data.length >= 1).all() and set(data.reward.tolist()) <= {-1, 0, 1}
        keep = np.ones(len(data.n), bool)
        with torch.no_grad():
            for group in np.array_split(np.arange(len(data.length)), max(1, len(data.length) // 16)):
                ids, logits, value, choices, n = learner.forward(data, group, keep)
                logits, value, choices, n = logits.cpu(), value.float().cpu(), choices.cpu(), n.cpu()
                legal = torch.arange(CHOICES)[None] < n[:, None]
                logp = torch.log_softmax(logits.float(), -1)
                old = torch.from_numpy(data.logp[ids])
                worst_p = max(worst_p, (logp - old)[legal].abs().max().item())
                worst_v = max(worst_v, (value - torch.from_numpy(data.value[ids])).abs().max().item())
                mag = train.magnet(choices, legal, "attack_switch").exp() * legal
                assert torch.allclose(mag.sum(-1), torch.ones(len(ids)), atol=1e-6)
        r, a = returns_and_advantages(data, cfg.td_lambda, cfg.gae_lambda)
        pr, pa = plain_returns(data, cfg.td_lambda, cfg.gae_lambda)
        assert np.allclose(r.numpy(), pr, atol=1e-5) and np.allclose(a.numpy(), pa, atol=1e-5)
        assert ((r >= -1e-6) & (r <= 1 + 1e-6)).all()
        saved = data.truncated
        data.truncated = np.random.default_rng(take).random(len(data.length)) < 0.5
        tr, ta = returns_and_advantages(data, cfg.td_lambda, cfg.gae_lambda)
        pr, pa = plain_returns(data, cfg.td_lambda, cfg.gae_lambda)
        assert np.allclose(tr.numpy(), pr, atol=1e-5) and np.allclose(ta.numpy(), pa, atol=1e-5)
        data.truncated = saved
        worst_g = max(worst_g, accumulation_gap(learner, data, r, a, np.random.default_rng(take)))
        total += len(data.n)
        long = int((data.length > args.max_updates).sum())
        print(f"take {take}: {len(data.length)} trajectories, {len(data.n)} decisions "
              f"({long} trajectories past max_updates), {buffer.size} carried over")
    gaps = (f"learner vs actor: log-probs {worst_p:.2e}, values {worst_v:.2e}; "
            f"accumulated vs one-pass gradients {worst_g:.2e} (relative)")
    if args.amp:
        print(f"bf16 (not checked): {total} decisions; {gaps}")
        return
    print(f"ok: {total} decisions on {args.device}; {gaps}")
    assert worst_p < 1e-4 and worst_v < 1e-4 and worst_g < 1e-4


if __name__ == "__main__":
    main()

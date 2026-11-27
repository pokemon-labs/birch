"""Checks the torch-free net (src/net.hpp, python/arena/actor.py) against
torch's CausalActor (2026-11-27; oak's ataraxos/tests/py/check_net.py's).
Needs torch and birch._ext._net; --env needs birch._ext._env too.

    python tools/arena/check_net.py WEIGHTS.npz NET.bin --env [--battles 16] [--steps 300] [--seed 1] \\
        [--teams teams/selfplay/adv_ou_teams_showdown.txt] [--record STREAM.npz] [--ckpt CKPT]
    python tools/arena/check_net.py WEIGHTS.npz NET.bin --replay STREAM.npz
    (both: [--threads 2] [--tol 1e-4])

WEIGHTS.npz and NET.bin: tools/arena/export_weights.py's two outputs of the
same checkpoint. torch's net is make_net(SIZES[size]) with the npz's state
dict (strict), its actor CausalActor on the CPU in float32 (amp off), as
the ladder bot runs it.

1. config: the C++ net's (from the .bin) is torch's; with --ckpt, every
   tensor of the npz equals torch.load's EMA tensor exactly.
2. decisions: both actors act on the same decisions, step after step: with
   --env, a self-play env from a reset through --steps steps (torch's picks
   played; many games, so new-game cache restarts and positions past the
   window are covered), saved with --record; with --replay, a recorded
   stream. At every step: the same legal set, the legal choices'
   probabilities and the value logits within --tol (pkmn.ai's fp32 bar is
   1e-4), log-probs within --tol where torch's probability is at least 1e-6
   (below that float32's rounding of a logit dominates: 2026-11-27's worst
   log-prob gap, 9.9e-5, was at p 3.7e-17), and the same argmax wherever
   torch's top two differ by more than --tol (every argmax difference is
   counted and printed).
3. prefill (--env): decide=False writes the same cache as decide=True.
4. the caches: every used slot's keys and values within --tol at the end.
Prints the max differences and both sides' decisions per second; exits 1 on
a failure."""

import argparse
import os
import sys
import time

import numpy as np
import torch

from birch.arena.actor import Actor, load
from birch.nn.causal import SIZES, make_actor, make_net

FIELDS = ("battle", "game", "player", "tokens", "offsets", "request", "state", "choices", "n")
CONFIG = ("d", "heads", "window", "ff", "field_d", "line_ff", "max_lines", "max_pos", "depth", "update_depth",
          "causal_depth", "state")


def torch_net(npz):
    z = np.load(npz)
    size = str(z["__size__"])
    net = make_net(SIZES[size]).eval()
    net.load_state_dict({k: torch.from_numpy(z[k].copy()) for k in z.files if k != "__size__"})
    return net, size


def check_config(net_t, net_c):
    got = net_c.config
    for k in CONFIG:
        assert got[k] == getattr(net_t.c, k), (k, got[k], getattr(net_t.c, k))
    print(f"config: {got}")


def check_ckpt(ckpt, npz):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    z = np.load(npz)
    names = set(z.files) - {"__size__"}
    assert names == set(ck["ema"]), sorted(names ^ set(ck["ema"]))[:5]
    for k, v in ck["ema"].items():
        assert z[k].shape == tuple(v.shape) and np.array_equal(z[k], v.float().numpy()), k
    assert str(z["__size__"]) == ck["config"]["size"]
    print(f"export: {len(names)} tensors equal to torch.load's EMA, size {ck['config']['size']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="export_weights.py's .npz")
    ap.add_argument("net", help="export_weights.py's .bin")
    ap.add_argument("--env", action="store_true")
    ap.add_argument("--replay", default="")
    ap.add_argument("--record", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--battles", type=int, default=16)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--teams", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "teams",
                                                    "selfplay", "adv_ou_teams_showdown.txt"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args()
    if a.env == bool(a.replay):
        sys.exit("one of --env and --replay")
    torch.set_num_threads(a.threads)
    if a.ckpt:
        check_ckpt(a.ckpt, a.weights)
    net_t, size = torch_net(a.weights)
    net_c = load(a.net, a.threads)
    check_config(net_t, net_c)

    if a.env:
        from birch.env import SelfPlay

        B = a.battles
        env = SelfPlay(B, a.seed, teams=[a.teams], state=bool(net_t.c.state), threads=a.threads)
        steps = None
    else:
        z = np.load(a.replay)
        B, n_steps = int(z["battles"]), int(z["steps"])
        steps = [{f: z[f"s{i}_{f}"] for f in FIELDS} for i in range(n_steps)]
    ref = make_actor(net_t, B, "cpu", amp=False)
    ours = Actor(net_c, B, np.random.default_rng(a.seed))
    record = []
    worst = {"logp": 0.0, "value": 0.0, "p": 0.0, "p_at_logp": 0.0}
    decisions, t_ref, t_ours, flips, mismatches, games, long_t = 0, 0.0, 0.0, 0, 0, 0, 0
    obs = env.reset() if a.env else None
    for step in range(a.steps if a.env else len(steps)):
        if not a.env:
            obs = steps[step]
        D = len(obs["n"])
        if D == 0:
            if a.env:
                obs = env.step(np.zeros(0, np.uint8))
            continue
        if a.record:
            record.append({f: np.array(obs[f]) for f in FIELDS})
        tic = time.perf_counter()
        picks, lp_t, v_t = ref.act(obs)
        t_ref += time.perf_counter() - tic
        lp_t, v_t = lp_t.numpy(), v_t.numpy()
        if a.env and step == 3:  # prefill: the same cache writes without the decision block
            k0, v0, t0, g0 = ours.k.copy(), ours.v.copy(), ours.t.copy(), ours.game.copy()
            key, t = ours.positions(obs)
            ours.run(obs, key, t, decide=False)
            kp, vp = ours.k.copy(), ours.v.copy()
            ours.k[...], ours.v[...], ours.t[...], ours.game[...] = k0, v0, t0, g0
        key = obs["battle"].astype(np.int64) * 2 + obs["player"]
        long_t = max(long_t, int(np.where(ours.game[key] == obs["game"].astype(np.int64), ours.t[key], 0).max()))
        tic = time.perf_counter()
        _, lp_c, v_c = ours.act(obs)
        t_ours += time.perf_counter() - tic
        if a.env and step == 3:
            assert np.array_equal(kp, ours.k) and np.array_equal(vp, ours.v), "prefill's cache differs"
        legal = np.arange(lp_t.shape[1])[None] < obs["n"][:, None].astype(np.int64)
        assert (np.isfinite(lp_c) == legal).all(), f"step {step}: legal sets differ"
        d_lp = np.abs(np.where(legal, lp_t, 0) - np.where(legal, lp_c, 0)).max()
        d_lp_live = np.abs(np.where(legal & (lp_t >= np.log(1e-6)), lp_t - np.where(legal, lp_c, 0), 0)).max()
        d_p = np.abs(np.where(legal, np.exp(lp_t) - np.exp(lp_c), 0)).max()
        d_v = np.abs(v_t - v_c).max()
        if d_lp > worst["logp"]:  # and the probability of the choice it's at
            worst["p_at_logp"] = float(np.exp(lp_t.flat[np.argmax(np.abs(np.where(legal, lp_t - lp_c, 0)))]))
        worst["logp"] = max(worst["logp"], float(d_lp))
        worst["value"] = max(worst["value"], float(d_v))
        worst["p"] = max(worst["p"], float(d_p))
        worst["logp_live"] = max(worst.get("logp_live", 0.0), float(d_lp_live))
        if d_p > a.tol or d_v > a.tol or d_lp_live > a.tol:
            sys.exit(f"FAIL step {step}: |d p| {d_p:.2e}, |d value| {d_v:.2e}, |d logp| at p >= 1e-6 "
                     f"{d_lp_live:.2e} (tol {a.tol:g})")
        top = np.sort(np.where(legal, lp_t, -np.inf), -1)
        clear = (top[:, -1] - top[:, -2] > a.tol) | (obs["n"] < 2)
        differ = lp_t.argmax(-1) != lp_c.argmax(-1)
        flips += int((differ & clear).sum())
        mismatches += int(differ.sum())
        decisions += D
        if a.env:
            obs = env.step(picks)
            games += len(obs["end_battle"])
    used = ref.t.numpy()[: 2 * B] > 0
    dk = np.abs(ref.k.float().numpy()[:, : 2 * B][:, used] - ours.k[:, used]).max()
    dv = np.abs(ref.v.float().numpy()[:, : 2 * B][:, used] - ours.v[:, used]).max()
    print(f"decisions: {decisions} ({'env, ' + str(games) + ' games ended' if a.env else 'replay'}; positions up to "
          f"{long_t}, window {net_t.c.window}); max |d logp| {worst['logp']:.2e} (at p {worst['p_at_logp']:.1e}; at p >= 1e-6 "
          f"{worst.get('logp_live', 0.0):.2e}), "
          f"|d p| {worst['p']:.2e}, |d value| {worst['value']:.2e}, "
          f"cache k {dk:.2e} v {dv:.2e}; argmax differences {mismatches} ({flips} with a clear top); "
          f"torch {decisions / t_ref:.0f}/s, C++ {decisions / t_ours:.0f}/s ({a.threads} threads)")
    if a.record:
        out = {"battles": np.array(B), "steps": np.array(len(record))}
        for i, s in enumerate(record):
            out.update({f"s{i}_{f}": v for f, v in s.items()})
        np.savez_compressed(a.record, **out)
        print(f"recorded {len(record)} steps to {a.record} ({os.path.getsize(a.record) / 2**20:.1f} MiB)")
    if flips or dk > a.tol or dv > a.tol:
        sys.exit(f"FAIL: {flips} argmax flips with a clear top; caches k {dk:.2e} v {dv:.2e}")
    if long_t < net_t.c.window:
        print(f"note: no position reached the window ({long_t} < {net_t.c.window})")
    print("ok")


if __name__ == "__main__":
    main()

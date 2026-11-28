"""Checks the torch-free net (src/net.hpp, python/_ext/net.cpp) and its GPU
forward (src/net_metal.mm, macOS) against torch's CausalActor (2026-11-28).
No checkpoint needed: each size is a seeded CausalPolicy with noise added
to every parameter (so zero-initialised ones count too), written by
export.write_module. macOS CI runs it (.github/workflows/net-macos.yml).

    python tests/py/check_net.py [--sizes cs_tiny,cs,cs2] [--steps 8] [--rows 48] \\
        [--seed 0] [--threads 3] [--tol 2e-3] [--gpu auto|on|off]

Per size: `--steps` batches of random in-range inputs (python/nn/cpp.py's
probe_obs) on the same cache slots, so positions run past the window and
some rows start new games; at every step the legal log-probs and the
value logits within --tol of torch's (CPU, float32), the same legal sets;
the caches within --tol at the end. `--gpu on` fails without a usable
Metal device, `auto` skips the GPU then."""

import argparse
import os
import tempfile
import time

import numpy as np
import torch

from birch.nn import cpp, export
from birch.nn.causal import SIZES, CausalActor, CausalPolicy


def compare(name, lp_t, v_t, lp, v, tol):
    legal = np.isfinite(lp_t)
    assert (np.isfinite(lp) == legal).all(), f"{name}: legal sets differ"
    d_lp = float(np.abs(np.where(legal, lp_t - lp, 0)).max())
    d_v = float(np.abs(v_t - v).max())
    assert d_lp <= tol and d_v <= tol, f"{name}: logp {d_lp:.2e} value {d_v:.2e}"
    return d_lp, d_v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="cs_tiny,cs,cs2")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--rows", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--tol", type=float, default=2e-3)
    ap.add_argument("--gpu", default="auto", choices=["auto", "on", "off"])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tmp = tempfile.mkdtemp()
    gpu_why = None
    for size in a.sizes.split(","):
        torch.manual_seed(a.seed)
        net = CausalPolicy(SIZES[size]).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        path = os.path.join(tmp, f"{size}.bin")
        export.write_module(net, path)
        B = a.rows // 2
        ref = CausalActor(net, B, "cpu", amp=False)
        nets = {"cpu": cpp.load(path, a.threads)}
        if a.gpu != "off":
            g = cpp.load(path, a.threads)
            why = g.set_gpu(True)
            if why:
                gpu_why = why
                assert a.gpu != "on", f"no GPU: {why}"
            else:
                ok, how = cpp.check_gpu(g)
                assert ok, f"{size}: the GPU's random batches: {how}"
                nets["gpu"] = g
        actors = {k: cpp.Actor(n, B) for k, n in nets.items()}
        rng = np.random.default_rng(a.seed)
        game = np.zeros(a.rows, np.uint32)
        worst = {k: [0.0, 0.0] for k in actors}
        secs = {k: 0.0 for k in ["torch", *actors]}
        R = ref.R
        for step in range(a.steps * (1 + (R + 1) // a.steps)):  # past the window
            obs = cpp.probe_obs(rng, a.rows)
            game[rng.random(a.rows) < 0.1] += 1  # some rows start a new game
            obs.update(battle=np.repeat(np.arange(B, dtype=np.uint32), 2), player=np.tile(np.uint8([0, 1]), B),
                       game=game.copy())
            tic = time.perf_counter()
            with torch.no_grad():
                _, lp_t, v_t = ref.act(obs)
            secs["torch"] += time.perf_counter() - tic
            lp_t, v_t = lp_t.numpy(), v_t.numpy()
            for k, act in actors.items():
                tic = time.perf_counter()
                _, lp, v = act.act(obs)
                secs[k] += time.perf_counter() - tic
                d = compare(f"{size} {k} step {step}", lp_t, v_t, lp, v, a.tol)
                worst[k] = [max(worst[k][0], d[0]), max(worst[k][1], d[1])]
        used = ref.t.numpy() > 0
        for k, act in actors.items():
            dk = float(np.abs(ref.k.numpy()[:, used] - act.k[:, used]).max())
            dv = float(np.abs(ref.v.numpy()[:, used] - act.v[:, used]).max())
            assert dk <= a.tol and dv <= a.tol, f"{size} {k}: caches k {dk:.2e} v {dv:.2e}"
            print(f"{size} {k}: max |d logp| {worst[k][0]:.2e}, |d value| {worst[k][1]:.2e}, cache k {dk:.2e} "
                  f"v {dv:.2e} ({secs[k]:.2f} s; torch {secs['torch']:.2f} s)")
    if gpu_why:
        print(f"GPU skipped: {gpu_why}")
    print("ok")


if __name__ == "__main__":
    main()

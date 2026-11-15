"""Checks src/infer/net.hpp, the C++ forward pass, against CausalActor on
the CPU (draft, 2026-11-09):

    ~/oak/.venv/bin/python tests/py/test_infer.py [--build build]

A small net (4 heads, 2-layer decision block, a window of 5 so the ring
wraps, max_lines 8 so long updates are cut) with every weight perturbed
(LayerNorms and biases off their initial values) plays self-play games on
random teams with greedy picks; each decision's inputs and torch's logits
and value are dumped, exported with birch.play.export_net, and
build/check_infer runs them through a Session per (battle, player, game).
"""

import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

import birch.env
from birch.nn import CHOICES
from birch.nn.causal import CausalActor, CausalConfig, CausalPolicy
from birch.play.export_net import export

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=os.path.join(ROOT, "build"))
    ap.add_argument("--steps", type=int, default=150)
    a = ap.parse_args()
    torch.manual_seed(0)
    c = CausalConfig(d=48, heads=4, ff=96, depth=2, update_depth=2, field_d=8, line_ff=64, max_lines=8,
                     causal_depth=2, window=5)
    net = CausalPolicy(c).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    tmp = tempfile.mkdtemp(prefix="test_infer_")
    wpath, dpath = os.path.join(tmp, "net.bin"), os.path.join(tmp, "dump.bin")
    export(net, wpath)

    battles = 4
    env = birch.env.SelfPlay(battles, 7, max_turns=60, state=True)
    actor = CausalActor(net, battles, "cpu", amp=False)
    obs = env.reset()
    rows = []
    for _ in range(a.steps):
        picks, logp, value = actor.act(obs, greedy=True)
        off = obs["offsets"]
        for i in range(len(obs["n"])):
            n = int(obs["n"][i])
            rows.append((int(obs["battle"][i]), int(obs["player"][i]), int(obs["game"][i]),
                         obs["tokens"][off[i]:off[i + 1]], obs["request"][i], obs["state"][i], n,
                         obs["choices"][i], logp[i, :n].numpy(), value[i].numpy()))
        obs = env.step(picks)
    with open(dpath, "wb") as f:
        f.write(struct.pack("<I", len(rows)))
        for b, p, g, tok, req, st, n, ch, lp, v in rows:
            f.write(struct.pack("<IBII", b, p, g, len(tok)))
            f.write(np.ascontiguousarray(tok, "<i2").tobytes())
            f.write(np.ascontiguousarray(req, "<i2").tobytes())
            f.write(np.ascontiguousarray(st, "<i2").tobytes())
            f.write(struct.pack("<B", n))
            chp = np.zeros(CHOICES, np.uint8)
            chp[:len(ch)] = ch[:CHOICES]
            f.write(chp.tobytes())
            f.write(np.ascontiguousarray(lp, "<f4").tobytes())
            f.write(np.ascontiguousarray(v, "<f4").tobytes())
    lengths = [len(r[3]) for r in rows]
    print(f"{len(rows)} decisions, {len(set((r[0], r[1], r[2]) for r in rows))} games x sides, "
          f"{sum(l > c.max_lines for l in lengths)} updates over max_lines")
    r = subprocess.run([os.path.join(a.build, "check_infer"), wpath, dpath], capture_output=True, text=True)
    print(r.stdout + r.stderr, end="")
    assert r.returncode == 0
    print("check_infer: the C++ forward pass matches torch: ok")


if __name__ == "__main__":
    sys.exit(main())

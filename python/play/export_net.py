"""A checkpoint's weights as src/infer/net.hpp's file (draft, 2026-11-09, for
the release binary): every float tensor of the state dict, float32, by name.

    python -m birch.play.export_net --ckpt runs/ax2000/ckpt2500.pt --out net.bin [--weights ema]

Layout (little-endian): b"BIRCHNN1", u32 12, the CausalConfig ints (d,
heads, ff, depth, update_depth, field_d, line_ff, max_lines, causal_depth,
window, max_pos, state), u32 tensor count, then per tensor u16 name length,
the name, u8 ndim, u32 dims, f32 data.
"""

import argparse
import struct

import numpy as np
import torch

MAGIC = b"BIRCHNN1"
FIELDS = ("d", "heads", "ff", "depth", "update_depth", "field_d", "line_ff", "max_lines", "causal_depth", "window",
          "max_pos", "state")


def export(net, path):
    """Writes CausalPolicy `net`'s weights to `path`."""
    c = net.c
    sd = {k: v for k, v in net.state_dict().items() if v.is_floating_point()}
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(FIELDS)))
        f.write(struct.pack(f"<{len(FIELDS)}i", *[int(getattr(c, k)) for k in FIELDS]))
        f.write(struct.pack("<I", len(sd)))
        for name, t in sd.items():
            b = name.encode()
            a = t.detach().float().cpu().contiguous().numpy().astype("<f4")
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<B", a.ndim))
            f.write(struct.pack(f"<{a.ndim}I", *a.shape))
            f.write(a.tobytes())


def main(argv=None):
    from birch.eval.agents import load_policy
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", default="ema", choices=["ema", "net"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    net = load_policy(a.ckpt, "cpu", a.weights)
    export(net, a.out)
    print(f"{a.out}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params")


if __name__ == "__main__":
    main()

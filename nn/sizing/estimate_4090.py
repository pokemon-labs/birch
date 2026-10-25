"""Estimated RTX 4090 batched inference time for nn/move_net.py and
nn/sizing/cached_move_net.py, without a GPU.
~/.venv/bin/python nn/sizing/estimate_4090.py

A per-kernel roofline: each kernel takes max(FLOPs / achieved compute,
bytes / achieved bandwidth) + a fixed per-kernel cost, summed over the
forward pass. bf16 weights and activations. The parameter count and the
FLOPs come from the real module (checked against FlopCounterMode); the
time is a model, unverified until measured on a rented 4090.
"""

import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # nn/
from cached_move_net import CachedConfig, CachedMoveNet
from history_net import SLOTS, HistoryConfig, HistoryNet
from move_net import CHOICES, COLUMNS, REQUEST_FIELDS, REQUEST_TOKENS, Config, MoveNet

# RTX 4090 spec sheet (Ada whitepaper, from memory: check before relying on it).
PEAK_BF16 = 165e12  # dense tensor-core FLOP/s, fp32 accumulate (330 with fp16 accumulate)
BANDWIDTH = 1008e9  # GDDR6X bytes/s
PCIE = 22e9  # pinned host-to-device, PCIe 4.0 x16, effective
# Assumptions.
GEMM_EFF = 0.6  # of PEAK_BF16 on large GEMMs
MEM_EFF = 0.8  # of BANDWIDTH
KERNEL_US = {"graphed": 2.0, "eager": 6.0}  # fixed cost per kernel
BF16 = 2
NEW_TOKENS = 5.3  # log tokens per decision, bench_server's random self-play (2026-10-23)


def kernels(c: Config, B: int):
    """(flops, bytes) per kernel of one forward pass over B decisions."""
    d, f, S = c.d, c.ff, 1 + REQUEST_TOKENS + c.log_len
    M = B * S
    act = M * d * BF16
    ks = []
    # Embedding: ~15 table gathers summed, the HP linear, the request; assume
    # torch.compile fuses the gathers into a few kernels, each reading and
    # writing the [M, d] activation.
    ks += [(0, 2 * act)] * 6
    for _ in range(c.depth):
        ks.append((0, 2 * act))  # LayerNorm
        ks.append((2 * M * d * 3 * d, act + 3 * act + 3 * d * d * BF16))  # QKV
        ks.append((4 * B * S * S * d, 4 * act))  # flash attention
        ks.append((2 * M * d * d, 2 * act + d * d * BF16))  # out proj
        ks.append((0, 3 * act))  # residual add
        ks.append((0, 2 * act))  # LayerNorm
        ks.append((2 * M * d * f, act + M * f * BF16 + d * f * BF16))  # FF1 (+GELU fused)
        ks.append((2 * M * f * d, M * f * BF16 + act + d * f * BF16))  # FF2
        ks.append((0, 3 * act))  # residual add
    ks.append((0, 2 * act))  # final LayerNorm
    ks += [(2 * B * d * d * 2 + 2 * B * d * 3, B * d * BF16 * 8)] * 4  # heads, keys, query, mask
    return ks


def kernels_cached(c: CachedConfig, B: int):
    """The cached net, one fused pass per batch: each decision's new log
    tokens (extend) and its value and request tokens (decide) packed into
    one varlen batch, every key and value read from a full window."""
    d, f, W = c.d, c.ff, c.log_len
    n = NEW_TOKENS + 1 + REQUEST_TOKENS  # rows per decision
    M = B * n
    act = M * d * BF16
    kv = B * 2 * W * d * BF16  # one layer's cached keys and values
    ks = [(0, 2 * act)] * 6
    for _ in range(c.depth):
        ks.append((0, 2 * act))
        ks.append((2 * M * d * 3 * d, act + 3 * act + 3 * d * d * BF16))
        ks.append((4 * M * (W + n) * d, 4 * act + kv))  # attention, reading the cache
        ks.append((0, B * NEW_TOKENS * 2 * d * BF16 * 2))  # write the new keys and values
        ks.append((2 * M * d * d, 2 * act + d * d * BF16))
        ks.append((0, 3 * act))
        ks.append((0, 2 * act))
        ks.append((2 * M * d * f, act + M * f * BF16 + d * f * BF16))
        ks.append((2 * M * f * d, M * f * BF16 + act + d * f * BF16))
        ks.append((0, 3 * act))
    ks.append((0, 2 * act))
    ks += [(2 * B * d * d * 2 + 2 * B * d * 3, B * d * BF16 * 8)] * 4
    return ks


def layers(c: Config, depth: int, B: int, S: float):
    """Kernels of `depth` pre-LN layers over B packed sequences of mean length S."""
    d, f, M = c.d, c.ff, B * S
    act = M * d * BF16
    ks = []
    for _ in range(depth):
        ks.append((0, 2 * act))
        ks.append((2 * M * d * 3 * d, act + 3 * act + 3 * d * d * BF16))
        ks.append((4 * B * S * S * d, 4 * act))
        ks.append((2 * M * d * d, 2 * act + d * d * BF16))
        ks.append((0, 3 * act))
        ks.append((0, 2 * act))
        ks.append((2 * M * d * f, act + M * f * BF16 + d * f * BF16))
        ks.append((2 * M * f * d, M * f * BF16 + act + d * f * BF16))
        ks.append((0, 3 * act))
    return ks


HISTORY = 20  # mean summaries per decision: about 38 decisions per side per game, random self-play
# Distinct lines per decision, as a share of NEW_TOKENS: a normal update's two
# decisions share every line but the HP lines and the foe's [silent] Pressure
# line, so their lines are embedded once; a forced switch has one decision.
# Assumed, not measured.
LINE_SHARE = 0.5


def kernels_history(c: HistoryConfig, B: int, H: float = HISTORY):
    """The hierarchical net per batch of B decisions: the line MLP and the
    UpdateEncoder on each decision's new chunk only (older summaries are
    stored), then the HistoryEncoder over the summaries and request; packed
    varlen sequences."""
    d, f, fd = c.d, c.ff, c.field_d
    L = B * NEW_TOKENS * LINE_SHARE
    ks = [(0, 2 * L * d * BF16)] * 6  # field gathers
    ks.append((2 * L * SLOTS * d * fd, L * SLOTS * (d + fd) * BF16 + SLOTS * d * fd * BF16))  # slot cuts, one batched GEMM
    ks.append((2 * L * SLOTS * fd * f, L * (SLOTS * fd + f) * BF16 + SLOTS * fd * f * BF16))  # MLP in (+GELU)
    ks.append((2 * L * f * d, L * (f + d) * BF16 + f * d * BF16))  # MLP out
    ks.append((0, 2 * L * d * BF16))  # LayerNorm
    ks += [(0, 2 * B * (1 + REQUEST_TOKENS) * d * BF16)] * 3  # request embedding, shared with the HistoryEncoder
    ks += layers(c, c.update_depth, B, 1 + 1 + REQUEST_TOKENS + NEW_TOKENS)  # summary, kind, request, lines
    ks.append((0, 2 * B * d * BF16))  # summary norm
    ks += layers(c, c.depth, B, 1 + REQUEST_TOKENS + H + (NEW_TOKENS if c.raw_latest else 0))
    ks.append((0, 2 * B * (1 + REQUEST_TOKENS) * d * BF16))
    ks += [(2 * B * d * d * 2 + 2 * B * d * 3, B * d * BF16 * 8)] * 4
    return ks


def estimate(c: Config, B: int, mode: str, cached=False, ks=None):
    """Seconds for the forward pass, and for the input's host-to-device copy."""
    t = 0.0
    for flops, nbytes in ks if ks is not None else (kernels_cached if cached else kernels)(c, B):
        t += max(flops / (PEAK_BF16 * GEMM_EFF), nbytes / (BANDWIDTH * MEM_EFF)) + KERNEL_US[mode] * 1e-6
    tokens = NEW_TOKENS if cached else c.log_len
    upload = B * (tokens * COLUMNS * 2 + REQUEST_FIELDS * 2 + CHOICES) / PCIE
    return t, upload


def table(c: Config, cached: bool):
    flops = sum(f for f, _ in (kernels_cached if cached else kernels)(c, 1))
    print(f"{'B':>6} {'graphed ms':>11} {'eager ms':>9} {'upload ms':>10} {'decisions/s':>12} {'TFLOP/s':>8}")
    for B in (1, 16, 64, 256, 1024, 4096, 16384):
        g, up = estimate(c, B, "graphed", cached)
        e, _ = estimate(c, B, "eager", cached)
        print(f"{B:>6} {g * 1e3:11.3f} {e * 1e3:9.3f} {up * 1e3:10.3f} {B / g:12.0f} {B * flops / g / 1e12:8.1f}")


def check_flops(c: Config):
    """Analytic GEMM + attention FLOPs against FlopCounterMode on the module, B = 1."""
    net = MoveNet(c).eval()
    log = torch.zeros(1, c.log_len, COLUMNS, dtype=torch.int16)
    log[:, :, 0] = 1  # every position real, so nothing is masked out
    req = torch.zeros(1, REQUEST_FIELDS, dtype=torch.int16)
    mask = torch.ones(1, CHOICES, dtype=torch.bool)
    torch.backends.mha.set_fastpath_enabled(False)  # the fused layer hides its FLOPs from the counter
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(log, req, mask)
    return sum(p.numel() for p in net.parameters()), fc.get_total_flops(), sum(f for f, _ in kernels(c, 1))


if __name__ == "__main__":
    c = Config()
    params, counted, analytic = check_flops(c)
    print(f"depth {c.depth} d {c.d} heads {c.heads} ff {c.ff} log_len {c.log_len} "
          f"(seq {1 + REQUEST_TOKENS + c.log_len}): {params / 1e6:.2f}M params, "
          f"{counted / 1e9:.2f} GFLOP/decision counted, {analytic / 1e9:.2f} analytic")
    table(c, False)

    cc = CachedConfig()
    net = CachedMoveNet(cc)
    flops = sum(f for f, _ in kernels_cached(cc, 1))
    cache_mb = cc.depth * 2 * cc.log_len * cc.d * BF16 / 1e6
    print(f"\ncached: window {cc.log_len}, {NEW_TOKENS} new log tokens per decision: "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params, {flops / 1e9:.2f} GFLOP/decision, "
          f"{cache_mb:.2f} MB cache per side per game")
    table(cc, True)

    print()
    for raw in (False, True):
        hc = HistoryConfig(raw_latest=raw)
        params = sum(p.numel() for p in HistoryNet(hc).parameters())
        for H in (HISTORY, 40, 60):
            flops = sum(f for f, _ in kernels_history(hc, 1, H))
            print(f"history net, raw_latest {raw}, {H} summaries: {params / 1e6:.2f}M params, "
                  f"{flops / 1e9:.2f} GFLOP/decision")
            print(f"{'B':>6} {'graphed ms':>11} {'eager ms':>9} {'decisions/s':>12} {'TFLOP/s':>8}")
            for B in (1, 16, 64, 256, 1024, 4096):
                g, _ = estimate(hc, B, "graphed", ks=kernels_history(hc, B, H))
                e, _ = estimate(hc, B, "eager", ks=kernels_history(hc, B, H))
                print(f"{B:>6} {g * 1e3:11.3f} {e * 1e3:9.3f} {B / g:12.0f} {B * flops / g / 1e12:8.1f}")

    # Lower precisions, the history net (raw_latest, HISTORY summaries).
    hc = HistoryConfig()
    print(f"\nhistory net by precision, {HISTORY} summaries, raw_latest, graphed, decisions/s")
    peak, width = PEAK_BF16, BF16
    for name, p, w in (("bf16/fp16, fp32 accumulate", 165e12, 2), ("fp16, fp16 accumulate", 330e12, 2),
                       ("fp8 GEMMs, bf16 activations", 660e12, 2), ("fp8 GEMMs and activations", 660e12, 1)):
        globals().update(PEAK_BF16=p, BF16=w)
        row = [B / estimate(hc, B, "graphed", ks=kernels_history(hc, B))[0] for B in (64, 256, 1024)]
        print(f"{name:30} " + " ".join(f"B={B} {r / 1e3:.0f}k" for B, r in zip((64, 256, 1024), row)))
    globals().update(PEAK_BF16=peak, BF16=width)

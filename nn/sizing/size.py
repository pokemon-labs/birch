"""Parameters, FLOPs and CPU throughput of nn/move_net.py, and a 4090 estimate
from the FLOPs.  ~/.venv/bin/python nn/sizing/size.py"""

import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # nn/
from move_net import CHOICES, COLUMNS, REQUEST_FIELDS, Config, MoveNet


def inputs(B, L, fill):
    log = torch.zeros(B, L, COLUMNS, dtype=torch.int16)
    n = int(L * fill)
    log[:, L - n:, 0] = torch.randint(1, 76, (B, n), dtype=torch.int16)
    log[:, L - n:, 5] = torch.randint(0, 371, (B, n), dtype=torch.int16)
    log[:, L - n:, 12] = 50
    log[:, L - n:, 13] = 100
    req = torch.randint(0, 4, (B, REQUEST_FIELDS), dtype=torch.int16)
    mask = torch.ones(B, CHOICES, dtype=torch.bool)
    return log, req, mask


def params(net):
    trunk = sum(p.numel() for p in net.trunk.parameters())
    total = sum(p.numel() for p in net.parameters())
    return total, trunk


torch.manual_seed(0)
print("config        params (trunk)   seq   fwd GFLOP/decision   CPU fp32 decisions/s (B=64)")
for L in (128, 256, 512, 1024):
    net = MoveNet(Config(log_len=L)).eval()
    total, trunk = params(net)
    log, req, mask = inputs(1, L, 1.0)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(log, req, mask)
    gflop = fc.get_total_flops() / 1e9
    B = 64
    log, req, mask = inputs(B, L, 1.0)
    with torch.inference_mode():
        net(log, req, mask)
        t = time.perf_counter()
        reps = 3
        for _ in range(reps):
            net(log, req, mask)
        dt = (time.perf_counter() - t) / reps
    print(f"L={L:<5}  {total/1e6:6.2f}M ({trunk/1e6:5.2f}M)  {L+12:5}   {gflop:8.2f}            {B/dt:8.0f}")

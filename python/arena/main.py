"""The pkmn.ai arena bot for gen3ou (ADV) — torch-free C++/Metal runtime with
Replicator Dynamics / MMD test-time search over birch's causal history net.

    python -m birch.arena.main --net net.bin --pool teams.txt --gpu \\
        [--algo rd_mat|rd_samp|mmd_team|mmd_pair|vanilla] \\
        [--budget 512] [--budget-tiers 256,512,1024,2048] [--target-sec 8.0]

Protocol (pkmn/ai arena/arbiter.ts):
- Prints `/ready` once everything is loaded (60 s limit).
- Stdin carries `|utm|<packed team>`, battle update chunks (our view),
  `|request|<JSON>`, and `|inactive|Time left: X sec this turn | ...`.
- Answers each decision request with an optional `/info <JSON>` line followed
  by one bare choice (`move 1`, `switch 3`, `default`), flushed to stdout.
- Diagnostics go to stderr.
- Refused choices (`|error| [Invalid choice]`) are tracked per rqid and never
  resent. If the client fails to parse the battle, plays on with `default`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import select
import sys
import time
import traceback

import numpy as np

from birch.arena.search import (
    ALGOS,
    CHOICES,
    NativeSearch,
    NativeSearchConfig,
    clip_policy_np,
)
from birch.client import Client
from birch.nn.cpp import Actor, check_gpu, load, probe_obs

SETTLE = 0.5  # seconds a request waits for its |inactive| line
HERE = os.path.dirname(os.path.abspath(__file__))
INFO_CHARS = 2048  # pkmn.ai's MAX_INFO_LINE_CHARS (server/protocol.ts)
INFO_POLICY = 8  # its MAX_INFO_POLICY_ENTRIES


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class Lines:
    """stdin's lines, with a timeout (select on the raw descriptor, so no
    buffered data hides from it)."""

    def __init__(self, fd=0):
        self.fd, self.buf, self.eof = fd, b"", False

    def get(self, timeout=None):
        """The next line (no newline), None after `timeout` seconds; EOFError
        at the end."""
        end = None if timeout is None else time.monotonic() + timeout
        while b"\n" not in self.buf:
            if self.eof:
                if self.buf:
                    line, self.buf = self.buf, b""
                    return line.decode("utf-8", "replace").rstrip("\r")
                raise EOFError
            if end is not None:
                left = end - time.monotonic()
                if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                    return None
            chunk = os.read(self.fd, 1 << 16)
            if chunk:
                self.buf += chunk
            else:
                self.eof = True
        line, _, self.buf = self.buf.partition(b"\n")
        return line.decode("utf-8", "replace").rstrip("\r")


def send(text: str) -> None:
    os.write(1, (text + "\n").encode())


def bare(cmd: str) -> str:
    """The Client's "/choose move 1|rqid" as the arena takes it: "move 1"."""
    if cmd.startswith("/choose "):
        cmd = cmd[len("/choose ") :]
    return cmd.split("|", 1)[0]


def info_line(win=None, policy=None, nodes=None, nps=None) -> str | None:
    """The `/info <JSON>` line, or None. pkmn.ai's parseAgentInfoPayload
    drops the whole line on one bad field, so: `win` a finite number in
    [0, 1], `nodes`/`nps` non-negative ints, `policy` 1-8 bare choices to
    numbers in [0, 1]."""
    out: dict[str, object] = {}
    if win is not None and math.isfinite(float(win)):
        out["win"] = round(min(1.0, max(0.0, float(win))), 4)
    if nodes is not None and math.isfinite(float(nodes)) and nodes >= 0:
        out["nodes"] = int(nodes)
    if nps is not None and math.isfinite(float(nps)) and nps >= 0:
        out["nps"] = int(round(float(nps)))
    top = sorted(
        (
            (float(p), c)
            for c, p in (policy or {}).items()
            if math.isfinite(float(p)) and p > 0
        ),
        reverse=True,
    )[:INFO_POLICY]
    pol = {}
    for p, c in top:
        rv = round(min(1.0, p), 4)
        if rv > 0.0:
            pol[c] = rv
    if pol:
        out["policy"] = pol
    for _ in range(2):
        if not out:
            return None
        line = "/info " + json.dumps(out, separators=(",", ":"))
        if len(line) <= INFO_CHARS:
            return line
        out.pop("policy", None)
    return None


class BudgetController:
    """Adaptive per-decision budget selector across rollout tiers.

    Measures live throughput (`rows_per_sec`) and `infs_per_rollout` via EMA,
    then picks the highest budget tier whose predicted wall time fits within
    both `--target-sec` and a safe fraction of the remaining turn clock.
    """

    def __init__(
        self,
        default_budget: int,
        tiers: list[int],
        *,
        depth: int,
        target_sec: float = 8.0,
        min_left: float = 10.0,
        clock_frac: float = 0.25,
    ):
        self.default_budget = max(1, int(default_budget))
        self.tiers = sorted({max(1, int(t)) for t in tiers})
        self.target_sec = float(target_sec)
        self.min_left = float(min_left)
        self.clock_frac = float(clock_frac)
        self.rows_per_sec: float | None = None
        self.infs_per_rollout: float = max(2.0, 2.0 * depth)
        self.last_search: float = 0.0

    def choose(self, left: float | None) -> int | None:
        """Returns rollout budget for this decision, or None to skip search."""
        if not self.tiers:
            if left is not None and left < max(self.min_left, 3.0 * self.last_search):
                return None
            return self.default_budget

        if left is not None and left < self.min_left:
            return None

        if self.rows_per_sec is None:
            return min(self.tiers, key=lambda t: abs(t - self.default_budget))

        cap = self.target_sec if self.target_sec > 0 else float("inf")
        if left is not None:
            cap = min(cap, max(0.0, (left - self.min_left) * self.clock_frac))
        if cap <= 0.0:
            return None

        chosen = None
        for t in self.tiers:
            est_s = (t * self.infs_per_rollout) / max(self.rows_per_sec, 1.0)
            if est_s <= cap:
                chosen = t
        if chosen is None and (left is None or left >= self.min_left + 5.0):
            est_min = (self.tiers[0] * self.infs_per_rollout) / max(
                self.rows_per_sec, 1.0
            )
            if left is None or est_min <= max(0.0, (left - self.min_left) * 0.5):
                chosen = self.tiers[0]
        return chosen

    def observe(self, rollouts: int, evals: int, wall_s: float) -> None:
        self.last_search = wall_s
        if wall_s <= 1e-4 or evals <= 0 or rollouts <= 0:
            return
        rps = evals / wall_s
        ipr = evals / rollouts
        alpha = 0.35
        if self.rows_per_sec is None:
            self.rows_per_sec = rps
            self.infs_per_rollout = ipr
        else:
            self.rows_per_sec = (1.0 - alpha) * self.rows_per_sec + alpha * rps
            self.infs_per_rollout = (1.0 - alpha) * self.infs_per_rollout + alpha * ipr


class Game:
    def __init__(
        self,
        args,
        net,
        search: NativeSearch | None = None,
        budget_ctrl: BudgetController | None = None,
        net_timing0: dict | None = None,
    ):
        self.args = args
        self.net = net
        self.search = search
        self.budget_ctrl = budget_ctrl
        self.net_timing0 = dict(net_timing0) if net_timing0 is not None else dict(net.timing)
        self.rng = np.random.default_rng(args.seed)
        self.client = Client()
        self.actor = Actor(net, 1, self.rng)
        self.broken = False
        self.chosen = None
        self.sent: str | None = None
        self.rqid = None
        self.refused: set[str] = set()
        self.buffer: list[str] = []
        self.request: str | None = None
        self.left: float | None = None
        self.turn = 0
        self.decisions = 0
        self.last_search = 0.0
        self.search_times: list[float] = []
        self.search_totals: dict[str, float] = {}
        self.tier_counts: dict[str, int] = {}

    def fail(self, where: str, e: Exception) -> None:
        if not self.broken:
            log(f"client failed in {where}, playing on with default:", repr(e))
            traceback.print_exc(file=sys.stderr)
        self.broken = True

    def flush(self) -> None:
        if self.buffer and not self.broken:
            try:
                self.client.feed("\n".join(self.buffer))
                unknown = self.client.unknown()
                if unknown:
                    log("unknown tags:", unknown)
            except Exception as e:  # noqa: BLE001
                self.fail("feed", e)
        self.buffer = []

    def _log_summary(self, end_line: str) -> None:
        t1 = self.net.timing
        t0 = self.net_timing0
        rows = int(t1["rows"] - t0["rows"])
        sec = float(t1["seconds"] - t0["seconds"])
        gpu_s = float(t1["gpu_seconds"] - t0["gpu_seconds"])
        cpu_s = max(0.0, sec - gpu_s)
        rps = rows / sec if sec > 0 else 0.0
        tiers_str = " ".join(f"{k}={v}" for k, v in sorted(self.tier_counts.items()))
        if self.search_times:
            st = np.asarray(self.search_times, dtype=np.float64)
            s_str = (
                f"search mean={st.mean():.2f}s p50={np.median(st):.2f}s "
                f"max={st.max():.2f}s"
            )
        else:
            s_str = "search=none"
        log(
            f"ended: {end_line} after {self.decisions} decisions, turn {self.turn}; "
            f"{s_str}; net={rows} rows in {sec:.2f}s (gpu {gpu_s:.2f}s, cpu {cpu_s:.2f}s, "
            f"{rps:.0f} r/s); tiers: {tiers_str or 'none'}"
        )
        if self.search_totals:
            tot_str = " ".join(
                f"{k}={v:.2f}s" for k, v in self.search_totals.items()
            )
            log(f"search totals: {tot_str}")

    def line(self, line: str) -> bool:
        """One stdin line; returns whether the game is over."""
        if self.chosen is not None:
            self.chosen = None
            if line.startswith("|error|"):
                log("refused:", line)
                if "[Invalid choice]" in line and self.sent is not None:
                    self.refused.add(self.sent)
        if line.startswith("|utm|"):
            return False
        if line.startswith("|request|"):
            self.flush()
            self.request = line[len("|request|") :]
            try:
                j = (
                    json.loads(self.request)
                    if self.request not in ("", "null")
                    else None
                )
            except ValueError:
                j = {}
            wait = (
                True
                if j is None
                else (j.get("wait") if isinstance(j, dict) else False)
            )
            rqid = j.get("rqid") if isinstance(j, dict) else None
            if rqid is None or rqid != self.rqid:
                self.rqid, self.refused = rqid, set()
            if wait:  # the bookkeeping still reads it
                self.answer(self.request)
                self.request = None
            return False
        if line.startswith("|inactive|"):
            m = re.match(r"\|inactive\|Time left: ([\d.]+) sec this turn", line)
            if m:
                self.left = float(m.group(1))
            if self.request is not None:
                self.answer(self.request)
                self.request = None
            return False
        if line.startswith("|error|"):
            log(line)
            return False
        if line.startswith("|turn|"):
            self.turn = int(line[6:]) if line[6:].isdigit() else self.turn
        self.buffer.append(line)
        if line.startswith("|win|") or line == "|tie" or line.startswith("|tie|"):
            self.flush()
            self._log_summary(line)
            return True
        return False

    def answer(self, text: str) -> None:
        """Decides a request (a wait is only read)."""
        if not self.broken:
            try:
                if not self.client.request(text):
                    return
                if self.client.n == 1:
                    if bare(self.client.choice(0)) in self.refused:
                        log("the one choice was refused for this request: default")
                        return self.send_default()
                    return self.choose(0, self.client.choice(0))
                return self.decide()
            except Exception as e:  # noqa: BLE001
                self.fail("request", e)
        try:
            if json.loads(text).get("wait"):
                return
        except (ValueError, AttributeError):
            pass
        self.send_default()

    def send_default(self) -> None:
        self.chosen = None
        self.sent = "default"
        self.left = None
        send("default")

    def decide(self) -> None:
        c = self.client
        d = c.take()
        obs = dict(
            d,
            battle=np.zeros(1, np.uint32),
            game=np.zeros(1, np.uint32),
            player=np.zeros(1, np.uint8),
        )
        tic = time.monotonic()
        _, logp, value = self.actor.act(obs)
        n = int(obs["n"][0])
        legal = np.arange(CHOICES) < n

        # Raw net value for /info winrate (and fallback policy)
        pv = np.exp(value[0] - value[0].max())
        pv /= pv.sum()
        win = float(pv[2] + 0.5 * pv[1])

        pol = clip_policy_np(
            np.exp(logp[0].astype(np.float64)),
            legal,
            self.args.clip,
            temp=self.args.temp,
        )
        pick = (
            int(np.argmax(np.where(legal, pol, -1.0)))
            if self.args.greedy
            else int(self.rng.choice(CHOICES, p=pol / pol.sum()))
        )
        how = "net"
        nodes, nps = None, None
        left = self.left
        self.last_search = 0.0

        budget = (
            self.budget_ctrl.choose(left)
            if (self.search is not None and self.budget_ctrl is not None)
            else None
        )
        if self.search is not None and budget is not None:
            t_s0 = time.monotonic()
            net0 = dict(self.net.timing)
            try:
                res = self.search.search_client(
                    c, self.actor, 0, obs, logp[0], budget=budget
                )
                if res is not None:
                    sp, spol, _sq, sv = res
                    pick, pol = sp, spol.astype(np.float64)
                    if math.isfinite(float(sv)):
                        win = min(1.0, max(0.0, 0.5 * (float(sv) + 1.0)))
                    how = f"{self.search.cfg.algo}:b{budget}"
                    nodes = self.search.last_rollouts
                else:
                    how = "net (unsearchable)"
            except Exception as e:  # noqa: BLE001
                log("search failed, playing net pick:", repr(e))
                traceback.print_exc(file=sys.stderr)
            self.last_search = time.monotonic() - t_s0
            if how.startswith(self.search.cfg.algo):
                self.search_times.append(self.last_search)
                for k, v in self.search.last_timing.items():
                    self.search_totals[k] = self.search_totals.get(k, 0.0) + float(v)
                if self.budget_ctrl is not None:
                    self.budget_ctrl.observe(
                        self.search.last_rollouts,
                        self.search.last_evals,
                        self.last_search,
                    )
                if nodes is not None and self.last_search > 0:
                    nps = nodes / self.last_search
                net1 = dict(self.net.timing)
                split = " ".join(
                    f"{k} {v:.2f}" for k, v in self.search.last_timing.items()
                )
                net_s = float(net1["seconds"] - net0["seconds"])
                gpu_s = float(net1["gpu_seconds"] - net0["gpu_seconds"])
                cpu_s = max(0.0, net_s - gpu_s)
                calls = int(net1["calls"] - net0["calls"])
                rows = int(net1["rows"] - net0["rows"])
                cur_rps = rows / net_s if net_s > 0 else 0.0
                rps_str = (
                    f" ema={self.budget_ctrl.rows_per_sec:.0f}r/s"
                    if (self.budget_ctrl and self.budget_ctrl.rows_per_sec)
                    else ""
                )
                log(
                    f"search split: {split}; net {net_s:.2f}s (gpu {gpu_s:.2f}s, cpu {cpu_s:.2f}s) "
                    f"over {calls} calls, {rows} rows ({cur_rps:.0f} r/s){rps_str}"
                )

        # Drop any choice refused for this rqid
        used = pol[:n].copy()
        for i in range(n):
            if bare(c.choice(i)) in self.refused:
                used[i] = 0.0
        if used.sum() <= 0:
            log("every choice was refused for this request: default")
            return self.send_default()
        if bare(c.choice(pick)) in self.refused:
            used /= used.sum()
            pick = int(np.argmax(used))
            how += ", refused before"
        else:
            used /= used.sum()

        self.decisions += 1
        self.tier_counts[how] = self.tier_counts.get(how, 0) + 1
        cmd = bare(c.choice(pick))
        info = None
        try:
            policy_map: dict[str, float] = {}
            for i in range(n):
                k = bare(c.choice(i))
                policy_map[k] = policy_map.get(k, 0.0) + float(used[i])
            info = info_line(win, policy_map, nodes, nps)
        except Exception as e:  # noqa: BLE001 (telemetry only)
            log("no /info:", repr(e))

        elapsed = time.monotonic() - tic
        log(
            f"turn {self.turn}: {cmd} ({how}, {elapsed:.2f}s, "
            f"win {win:.2f}, left {left})"
        )
        self.choose(pick, None, cmd, info)

    def choose(self, i: int, text=None, cmd=None, info=None) -> None:
        self.chosen = i
        self.left = None
        self.sent = cmd if cmd is not None else bare(text)
        if info:
            send(info)
        send(self.sent)


def parse_tiers(s: str) -> list[int]:
    if not s or not s.strip():
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def warm_up(
    net,
    batch_size: int = 128,
    *,
    bench: bool = False,
    batches: tuple[int, ...] = (1, 16, 64, 256),
    prefill_batches: tuple[int, ...] = (6, 64),
    lines: int = 20,
    iters: int = 3,
    emit=log,
) -> float | None:
    """Warm up the net (Metal pipelines/buffers or CPU caches) and return
    measured batched rows/sec to seed BudgetController.

    When `bench=True`, also logs a compact table of `wall_ms`, `gpu_ms`,
    `cpu_ms` (= wall - gpu), and `rows/s` across batch sizes for both
    `decide` and `prefill` (`decide=False`) so arena stderr shows real
    hardware bottlenecks for tuning Metal and search budgets.
    """
    rng = np.random.default_rng(99)
    max_b = max(
        [batch_size, *(batches if bench else ()), *(prefill_batches if bench else ())]
    )
    # Round battles to a multiple of 4 so K/V are page-size-aligned for zero-copy Metal.
    a = Actor(net, (((max_b + 1) // 2 + 3) // 4) * 4, rng=rng)
    # Cold warmup pass (allocates Metal buffers / compiles pipelines)
    wb0 = min(max_b, max(2, int(batch_size)))
    obs0 = probe_obs(rng, D=wb0, lines=lines)
    keys0 = np.arange(wb0, dtype=np.int64)
    t0_arr = np.full(wb0, 8, dtype=np.int64)
    a.run(obs0, keys0, t0_arr, decide=True)

    def _probe(D: int, decide: bool, n_it: int) -> tuple[float, float, float, float]:
        obs = probe_obs(rng, D=D, lines=lines)
        keys = np.arange(D, dtype=np.int64)
        t_arr = np.full(D, 8, dtype=np.int64)
        a.run(obs, keys, t_arr, decide=decide)  # warmup at this shape
        nt0 = dict(net.timing)
        tw0 = time.perf_counter()
        for _ in range(n_it):
            a.run(obs, keys, t_arr, decide=decide)
        wall_s = (time.perf_counter() - tw0) / n_it
        nt1 = dict(net.timing)
        gpu_s = float(nt1["gpu_seconds"] - nt0["gpu_seconds"]) / n_it
        cpu_s = max(0.0, wall_s - gpu_s)
        rps = D / max(wall_s, 1e-6)
        return wall_s * 1000.0, gpu_s * 1000.0, cpu_s * 1000.0, rps

    if not bench:
        _, _, _, rps = _probe(wb0, True, 1)
        return rps

    dev_label = (
        f"gpu {net.gpu_device or 'Metal'}{' fp16' if net.gpu_fp16 else ' fp32'}"
        if net.gpu
        else "cpu"
    )
    emit(
        f"bench ({dev_label}, lines={lines}): "
        f"{'op':8s} {'B':>4s} {'wall_ms':>8s} {'gpu_ms':>8s} {'cpu_ms':>8s} {'rows/s':>8s}"
    )
    seed_rps = None
    for D in batches:
        n_it = max(1, iters if D <= 64 else min(iters, 2))
        w_ms, g_ms, c_ms, rps = _probe(D, True, n_it)
        emit(f"bench: {'decide':8s} {D:4d} {w_ms:8.2f} {g_ms:8.2f} {c_ms:8.2f} {rps:8.0f}")
        seed_rps = rps
    for D in prefill_batches:
        n_it = max(1, iters if D <= 64 else min(iters, 2))
        w_ms, g_ms, c_ms, rps = _probe(D, False, n_it)
        emit(f"bench: {'prefill':8s} {D:4d} {w_ms:8.2f} {g_ms:8.2f} {c_ms:8.2f} {rps:8.0f}")
    return seed_rps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--net", default=os.path.join(HERE, "net.bin"), help="birch.nn.export weight file"
    )
    ap.add_argument(
        "--pool", default="", help="Team pool file for search (empty = no search)"
    )
    ap.add_argument("--no-search", action="store_true", help="Disable search (net only)")
    default_threads = min(8, int(os.environ.get("OMP_NUM_THREADS", "8") or 8))
    ap.add_argument(
        "--threads", type=int, default=default_threads, help="CPU threads for net & rollouts"
    )
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--act-rows", type=int, default=512)
    ap.add_argument("--ratio", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run the net on Metal GPU (checked against CPU at startup)",
    )
    ap.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use FP16 weights/activations with FP32 accumulation on Metal GPU",
    )

    # Search algorithm & shared settings
    ap.add_argument("--algo", default="rd_mat", choices=ALGOS)
    ap.add_argument("--budget", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--types-a", type=int, default=3)
    ap.add_argument("--types-b", type=int, default=3)
    ap.add_argument("--floor", type=float, default=0.25)
    ap.add_argument("--shrink", type=float, default=1.0)
    ap.add_argument(
        "--temp",
        "--temperature",
        dest="temp",
        type=float,
        default=1.0,
        help="Sampling temperature applied before --clip (<=0 for argmax)",
    )
    ap.add_argument(
        "--clip",
        "--min-prob",
        dest="clip",
        type=float,
        default=1.0,
        help="Zero actions with prob < clip / k before sampling (0=off, 1=uniform)",
    )
    ap.add_argument("--rollout-temp", type=float, default=1.0)
    ap.add_argument("--rollout-clip", type=float, default=0.0)
    ap.add_argument("--greedy", action="store_true")

    # Adaptive budget awareness
    ap.add_argument(
        "--budget-tiers",
        default="",
        help="Comma-separated rollout budget tiers for adaptive scaling (empty=fixed --budget)",
    )
    ap.add_argument(
        "--target-sec",
        type=float,
        default=8.0,
        help="Target seconds per search move when --budget-tiers is set (0=clock-only)",
    )
    ap.add_argument("--min-left", type=float, default=10.0)
    ap.add_argument("--clock-frac", type=float, default=0.25)

    # Vanilla / MMD params
    ap.add_argument("--worlds", type=int, default=0)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.002)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--foe-beta", type=float, default=-1.0)
    ap.add_argument(
        "--magnet", default="attack_switch", choices=("attack_switch", "uniform")
    )
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--no-extra", action="store_true")
    ap.add_argument("--mmd-iters", type=int, default=2000)
    ap.add_argument("--mmd-tol", type=float, default=1e-5)

    # RD params
    ap.add_argument("--rd-iters", type=int, default=500)
    ap.add_argument("--rd-lr", type=float, default=1.0)
    ap.add_argument("--rd-lr-decay", type=float, default=1.0)
    ap.add_argument("--ix-gamma", type=float, default=0.05)
    ap.add_argument("--rd-init-uniform", action="store_true")
    ap.add_argument("--rd-last", action="store_true")

    a = ap.parse_args(argv)
    if a.seed is None:
        a.seed = int.from_bytes(os.urandom(8), "little") >> 2

    tic = time.monotonic()
    net = load(a.net, a.threads)
    if a.gpu:
        t_gpu = time.monotonic()
        ok, how = check_gpu(net, fp16=a.fp16)
        dev_name = f" ({net.gpu_device}{', fp16' if net.gpu_fp16 else ', fp32'})" if (ok and net.gpu_device) else ""
        log(
            f"gpu {'on' if ok else 'off'}{dev_name}: "
            + (
                f"max difference from the CPU {how:.1e}"
                if isinstance(how, float)
                else str(how)
            )
            + f" ({time.monotonic() - t_gpu:.1f} s)"
        )

    search = None
    budget_ctrl = None
    if not a.no_search and a.pool:
        cfg = NativeSearchConfig(
            algo=a.algo,
            budget=a.budget,
            rounds=a.rounds,
            depth=a.depth,
            types_a=a.types_a,
            types_b=a.types_b,
            floor=a.floor,
            shrink=a.shrink,
            worlds=a.worlds,
            reps=a.reps,
            alpha=a.alpha,
            beta=a.beta,
            foe_beta=a.foe_beta,
            magnet=a.magnet,
            eta=a.eta,
            extra=not a.no_extra,
            mmd_iters=a.mmd_iters,
            mmd_tol=a.mmd_tol,
            rd_iters=a.rd_iters,
            rd_lr=a.rd_lr,
            rd_lr_decay=a.rd_lr_decay,
            ix_gamma=a.ix_gamma,
            init_from_net=not a.rd_init_uniform,
            use_avg=not a.rd_last,
            temp=a.temp,
            clip=a.clip,
            rollout_temp=a.rollout_temp,
            rollout_clip=a.rollout_clip,
            greedy=a.greedy,
            act_rows=a.act_rows,
        )
        search = NativeSearch(
            net,
            [a.pool],
            cfg,
            shards=a.shards,
            threads=a.threads,
            ratio=a.ratio,
            seed=a.seed,
        )
        tiers = parse_tiers(a.budget_tiers)
        budget_ctrl = BudgetController(
            a.budget,
            tiers,
            depth=a.depth,
            target_sec=a.target_sec,
            min_left=a.min_left,
            clock_frac=a.clock_frac,
        )
        log(
            f"search: algo={cfg.algo} d={cfg.depth} r={cfg.rounds} b={cfg.budget} "
            f"types={cfg.types_a}x{cfg.types_b} temp={cfg.temp} clip={cfg.clip} "
            f"rtemp={cfg.rollout_temp} rclip={cfg.rollout_clip} "
            f"tiers={tiers or 'fixed'} target_s={a.target_sec}"
        )

    # Warmup + throughput probe (seeds BudgetController before Turn 1
    # and logs real hardware rows/s + gpu/cpu split in the 16 KiB stderr head).
    try:
        if search is not None:
            if net.gpu:
                b_list = tuple(b for b in (1, 16, 64, 256, 512) if b <= a.act_rows)
                p_list = tuple(b for b in (6, 64) if b <= a.act_rows)
                iters = 3
            else:
                b_list = tuple(b for b in (1, 16, 64) if b <= a.act_rows)
                p_list = (6,)
                iters = 1
            eff_rps = warm_up(
                net,
                batch_size=b_list[-1] if b_list else 16,
                bench=True,
                batches=b_list,
                prefill_batches=p_list,
                iters=iters,
            )
            if eff_rps is not None and budget_ctrl is not None:
                budget_ctrl.rows_per_sec = eff_rps
                log(f"warmup: seed_rps={eff_rps:.0f} r/s")
        else:
            eff_rps = warm_up(net, batch_size=2, bench=False)
            if eff_rps is not None:
                log(f"warmup (B=2): {eff_rps:.0f} r/s")
    except Exception as e:  # noqa: BLE001
        log(f"warmup skipped: {e!r}")

    net_timing0 = dict(net.timing)
    log(
        f"loaded in {time.monotonic() - tic:.1f} s ({a.threads} threads, "
        f"net on the {'GPU' if net.gpu else 'CPU'}, cfg={net.config})"
    )
    send("/ready")

    game = Game(a, net, search, budget_ctrl, net_timing0=net_timing0)
    lines = Lines()
    try:
        while True:
            line = lines.get(SETTLE if game.request is not None else None)
            if line is None:  # no |inactive| after the request: answer anyway
                game.answer(game.request)
                game.request = None
                continue
            if game.line(line):
                break
    except EOFError:
        log("stdin closed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

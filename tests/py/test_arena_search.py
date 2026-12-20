"""End-to-end tests for the torch-free arena search (python/arena/search.py)
and arena driver (python/arena/main.py) on CPU with an exported cs_tiny net:

1. `bayes_nash_rd` equilibrium convergence (RPS, Matching Pennies, Bayesian 2x2).
2. `BudgetController` adaptive tier selection & clock safety.
3. `NativeSearch` on all 5 algos (`rd_mat`, `rd_samp`, `mmd_team`, `mmd_pair`,
   `vanilla`) over a real `birch.client.Client` decision with causal KV cache.
4. `birch.arena.main` subprocess stdio protocol (`/ready`, `/info` with win,
   policy, nodes, nps, bare choice, refused-choice fallback, clean exit).

    PYTHONPATH=python ~/.venv/bin/python tests/py/test_arena_search.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

from birch.arena.main import BudgetController, info_line
from birch.arena.search import (
    ALGOS,
    CHOICES,
    NativeSearch,
    NativeSearchConfig,
    bayes_nash_rd,
    clip_policy_np,
)
from birch.client import Client
from birch.nn import cpp, export
from birch.nn.causal import SIZES, CausalPolicy

TEAMS = "teams/ladder/hank.txt"

# Minimal valid Gen 3 OU battle log + request for p1 (Skarmory vs Tyranitar)
SAMPLE_LOG = [
    "|player|p1|magpie|1|",
    "|player|p2|foe|2|",
    "|teamsize|p1|6",
    "|teamsize|p2|6",
    "|gametype|singles",
    "|gen|3",
    "|tier|[Gen 3] OU",
    "|rule|Sleep Clause Mod: Limit one foe put to sleep",
    "|start",
    "|switch|p1a: Skarmory|Skarmory, M|334/334",
    "|switch|p2a: Tyranitar|Tyranitar, M|100/100",
    "|-weather|Sandstorm|[from] ability: Sand Stream|[of] p2a: Tyranitar",
    "|turn|1",
]

SAMPLE_REQUEST = {
    "active": [
        {
            "moves": [
                {"move": "Spikes", "id": "spikes", "pp": 32, "maxpp": 32, "target": "foeSide", "disabled": False},
                {"move": "Drill Peck", "id": "drillpeck", "pp": 32, "maxpp": 32, "target": "normal", "disabled": False},
                {"move": "Roar", "id": "roar", "pp": 32, "maxpp": 32, "target": "normal", "disabled": False},
                {"move": "Protect", "id": "protect", "pp": 16, "maxpp": 16, "target": "self", "disabled": False},
            ]
        }
    ],
    "side": {
        "name": "magpie",
        "id": "p1",
        "pokemon": [
            {
                "ident": "p1: Skarmory",
                "details": "Skarmory, M",
                "condition": "334/334",
                "active": True,
                "stats": {"atk": 196, "def": 376, "spa": 104, "spd": 202, "spe": 176},
                "moves": ["spikes", "drillpeck", "roar", "protect"],
                "baseAbility": "keeneye",
                "item": "leftovers",
            },
            {
                "ident": "p1: Blissey",
                "details": "Blissey, F",
                "condition": "651/651",
                "active": False,
                "stats": {"atk": 50, "def": 130, "spa": 186, "spd": 306, "spe": 146},
                "moves": ["seismictoss", "softboiled", "icebeam", "thunderwave"],
                "baseAbility": "naturalcure",
                "item": "leftovers",
            },
            {
                "ident": "p1: Swampert",
                "details": "Swampert, M",
                "condition": "404/404",
                "active": False,
                "stats": {"atk": 256, "def": 280, "spa": 206, "spd": 216, "spe": 140},
                "moves": ["earthquake", "icebeam", "hydropump", "protect"],
                "baseAbility": "torrent",
                "item": "leftovers",
            },
            {
                "ident": "p1: Tyranitar",
                "details": "Tyranitar, M",
                "condition": "342/342",
                "active": False,
                "stats": {"atk": 367, "def": 256, "spa": 203, "spd": 236, "spe": 243},
                "moves": ["dragondance", "rockslide", "earthquake", "hiddenpowerbug"],
                "baseAbility": "sandstream",
                "item": "leftovers",
            },
            {
                "ident": "p1: Zapdos",
                "details": "Zapdos",
                "condition": "384/384",
                "active": False,
                "stats": {"atk": 194, "def": 206, "spa": 286, "spd": 250, "spe": 270},
                "moves": ["thunderbolt", "hiddenpowergrass", "rest", "sleeptalk"],
                "baseAbility": "pressure",
                "item": "leftovers",
            },
            {
                "ident": "p1: Metagross",
                "details": "Metagross",
                "condition": "364/364",
                "active": False,
                "stats": {"atk": 369, "def": 296, "spa": 203, "spd": 216, "spe": 196},
                "moves": ["meteormash", "earthquake", "explosion", "rockslide"],
                "baseAbility": "clearbody",
                "item": "choiceband",
            },
        ],
    },
    "rqid": 1,
}


def test_bayes_nash_rd():
    # 1. Rock-Paper-Scissors: unique Nash is (1/3, 1/3, 1/3)
    Q_rps = np.array([[[[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]]])
    w = np.array([1.0])
    leg = np.ones((1, 3), dtype=bool)
    p1_avg, p2_avg, _, _, q1, q2 = bayes_nash_rd(Q_rps, w, w, leg, leg, iterations=600, lr=0.5)
    assert np.allclose(p1_avg[0], [1 / 3, 1 / 3, 1 / 3], atol=0.03), p1_avg
    assert np.allclose(p2_avg[0], [1 / 3, 1 / 3, 1 / 3], atol=0.03), p2_avg
    assert abs(float((p1_avg[0] * q1[0]).sum())) < 0.02

    # 2. Matching Pennies with masked 3rd illegal action
    Q_mp = np.zeros((1, 1, 3, 3))
    Q_mp[0, 0, :2, :2] = [[1.0, -1.0], [-1.0, 1.0]]
    leg2 = np.array([[True, True, False]])
    p1_avg, p2_avg, _, _, _, _ = bayes_nash_rd(Q_mp, w, w, leg2, leg2, iterations=600, lr=0.5)
    assert np.allclose(p1_avg[0], [0.5, 0.5, 0.0], atol=0.03), p1_avg
    assert np.allclose(p2_avg[0], [0.5, 0.5, 0.0], atol=0.03), p2_avg
    assert p1_avg[0, 2] == 0.0 and p2_avg[0, 2] == 0.0

    # 3. clip_policy_np
    p = clip_policy_np(np.array([0.8, 0.15, 0.05, 0.0]), np.array([True, True, True, False]), clip=0.5, temp=1.0)
    assert p[3] == 0.0 and p[2] == 0.0 and abs(p.sum() - 1.0) < 1e-9


def test_budget_controller():
    bc = BudgetController(512, [256, 512, 1024, 2048], depth=4, target_sec=8.0, min_left=10.0, clock_frac=0.25)
    assert bc.choose(150.0) == 512  # before first measurement
    assert bc.choose(5.0) is None  # below min_left
    bc.rows_per_sec = 4000.0  # fast GPU: 2048 * 8 / 4000 = 4.1s <= 8s
    assert bc.choose(150.0) == 2048
    assert bc.choose(20.0) == 1024  # clock cap = (20-10)*0.25 = 2.5s -> 1024*8/4000 = 2.05s
    bc.observe(512, 4096, 4.0)  # 1024 r/s
    assert bc.rows_per_sec is not None and bc.rows_per_sec < 4000.0


def _export_tiny_bin(tmp_dir: str) -> str:
    torch.manual_seed(7)
    net = CausalPolicy(SIZES["cs_tiny"]).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    path = os.path.join(tmp_dir, "cs_tiny.bin")
    export.write_module(net, path)
    return path


def _make_client_turn1() -> tuple[Client, dict]:
    c = Client()
    c.feed("\n".join(SAMPLE_LOG))
    ok = c.request(json.dumps(SAMPLE_REQUEST))
    assert ok and c.n >= 2
    d = c.take()
    obs = dict(
        d,
        battle=np.zeros(1, np.uint32),
        game=np.zeros(1, np.uint32),
        player=np.zeros(1, np.uint8),
    )
    return c, obs


def test_native_search_all_algos(bin_path: str):
    net = cpp.load(bin_path, threads=2)
    for algo in ALGOS:
        c, obs = _make_client_turn1()
        actor = cpp.Actor(net, 1, rng=np.random.default_rng(1))
        _, logp, _ = actor.act(obs)
        cfg = NativeSearchConfig(
            algo=algo,
            budget=24,
            rounds=2,
            depth=2,
            types_a=2,
            types_b=2,
            reps=1,
            rd_iters=50,
            mmd_iters=100,
            act_rows=4,
        )
        search = NativeSearch(net, [TEAMS], cfg, shards=2, threads=2, seed=42)
        res = search.search_client(c, actor, 0, obs, logp[0])
        assert res is not None, f"{algo} returned None"
        pick, pol, q, v = res
        n = int(obs["n"][0])
        assert 0 <= pick < n, f"{algo}: bad pick {pick} vs n={n}"
        assert pol.shape == (CHOICES,)
        assert abs(float(pol[:n].sum()) - 1.0) < 1e-4, f"{algo}: pol sum {pol[:n].sum()}"
        assert float(pol[n:].sum()) == 0.0, f"{algo}: mass on illegal actions"
        assert np.isfinite(q[:n]).all() and np.isfinite(v)
        assert search.last_rollouts > 0 and search.last_evals > 0
        print(f"algo={algo}: pick={pick} ({c.choice(pick)}) rollouts={search.last_rollouts} evals={search.last_evals} v={v:.3f}")


def test_arena_main_subprocess(bin_path: str):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.abspath("python")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-m",
            "birch.arena.main",
            "--net",
            bin_path,
            "--pool",
            TEAMS,
            "--threads",
            "2",
            "--shards",
            "2",
            "--algo",
            "rd_mat",
            "--budget",
            "24",
            "--budget-tiers",
            "16,24",
            "--rounds",
            "2",
            "--depth",
            "2",
            "--types-a",
            "2",
            "--types-b",
            "2",
            "--rd-iters",
            "50",
            "--seed",
            "123",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    ready = proc.stdout.readline().strip()
    assert ready == "/ready", f"expected /ready, got {ready!r}"

    # Feed battle start + request + inactive
    for line in SAMPLE_LOG:
        proc.stdin.write(line + "\n")
    proc.stdin.write("|request|" + json.dumps(SAMPLE_REQUEST) + "\n")
    proc.stdin.write("|inactive|Time left: 150 sec this turn | 150 sec total\n")
    proc.stdin.flush()

    first_out = proc.stdout.readline().strip()
    assert first_out.startswith("/info "), f"expected /info, got {first_out!r}"
    info = json.loads(first_out[len("/info ") :])
    assert 0.0 <= info["win"] <= 1.0
    assert isinstance(info["nodes"], int) and info["nodes"] > 0
    assert isinstance(info["nps"], int) and info["nps"] >= 0
    assert isinstance(info["policy"], dict) and len(info["policy"]) >= 1

    choice1 = proc.stdout.readline().strip()
    assert choice1.startswith("move ") or choice1.startswith("switch "), f"bad choice {choice1!r}"

    # Simulate refusal of choice1 and verify bot picks a different legal choice
    proc.stdin.write(f"|error|[Invalid choice] Can't do {choice1}\n")
    proc.stdin.write("|request|" + json.dumps(SAMPLE_REQUEST) + "\n")
    proc.stdin.write("|inactive|Time left: 145 sec this turn | 145 sec total\n")
    proc.stdin.flush()

    out2 = proc.stdout.readline().strip()
    if out2.startswith("/info "):
        choice2 = proc.stdout.readline().strip()
    else:
        choice2 = out2
    assert choice2 != choice1, f"resent refused choice {choice1!r}"

    # End game cleanly
    proc.stdin.write("|win|magpie\n")
    proc.stdin.flush()
    proc.stdin.close()
    rc = proc.wait(timeout=30)
    err = proc.stderr.read()
    assert rc == 0, f"non-zero exit {rc}:\n{err}"
    assert "ended: |win|magpie" in err, f"missing summary in stderr:\n{err}"
    assert "search failed" not in err and "client failed" not in err, f"errors in stderr:\n{err}"
    print("arena subprocess ok:", first_out, "->", choice1, "(retry ->", choice2 + ")")


def _make_client_turn2() -> tuple[Client, dict, cpp.Actor]:
    """Build a 2-turn Client (turn 1 decision taken, turn 1 resolved, turn 2
    decision ready) so history prefill has non-empty summaries."""
    c = Client()
    c.feed("\n".join(SAMPLE_LOG))
    assert c.request(json.dumps(SAMPLE_REQUEST)) and c.n >= 2
    d1 = c.take()
    obs1 = dict(
        d1,
        battle=np.zeros(1, np.uint32),
        game=np.zeros(1, np.uint32),
        player=np.zeros(1, np.uint8),
    )
    # Turn 1 plays out: Skarmory uses Spikes, Tyranitar uses Rock Slide
    turn1_log = [
        "|move|p1a: Skarmory|Spikes|p2a: Tyranitar",
        "|-sidestart|p2: foe|Spikes",
        "|move|p2a: Tyranitar|Rock Slide|p1a: Skarmory",
        "|-damage|p1a: Skarmory|250/334",
        "|-weather|Sandstorm|[upkeep]",
        "|-heal|p1a: Skarmory|270/334|[from] item: Leftovers",
        "|upkeep",
        "|turn|2",
    ]
    c.feed("\n".join(turn1_log))
    req2 = json.loads(json.dumps(SAMPLE_REQUEST))
    req2["rqid"] = 2
    req2["active"][0]["moves"][0]["pp"] = 31
    req2["side"]["pokemon"][0]["condition"] = "270/334"
    assert c.request(json.dumps(req2)) and c.n >= 2
    d2 = c.take()
    obs2 = dict(
        d2,
        battle=np.zeros(1, np.uint32),
        game=np.zeros(1, np.uint32),
        player=np.zeros(1, np.uint8),
    )
    return c, obs1, obs2


def test_multiturn_prefill(bin_path: str):
    """Verify causal history prefill works across multiple turns with rd_mat."""
    net = cpp.load(bin_path, threads=2)
    c, obs1, obs2 = _make_client_turn2()
    actor = cpp.Actor(net, 1, rng=np.random.default_rng(2))
    actor.act(obs1)  # advance real actor's KV cache on turn 1
    _, logp2, _ = actor.act(obs2)  # advance real actor's KV cache on turn 2
    assert int(actor.t[0]) == 2
    cfg = NativeSearchConfig(
        algo="rd_mat",
        budget=24,
        rounds=2,
        depth=2,
        types_a=2,
        types_b=2,
        rd_iters=50,
    )
    search = NativeSearch(net, [TEAMS], cfg, shards=2, threads=2, seed=99)
    res = search.search_client(c, actor, 0, obs2, logp2[0])
    assert res is not None
    pick, pol, q, v = res
    n = int(obs2["n"][0])
    assert 0 <= pick < n and abs(float(pol[:n].sum()) - 1.0) < 1e-4
    assert np.isfinite(q[:n]).all() and np.isfinite(v)
    assert search.last_rollouts > 0 and search.last_timing["prefill"] >= 0.0
    print(f"multiturn prefill ok: pick={pick} ({c.choice(pick)}) rollouts={search.last_rollouts} evals={search.last_evals}")


def main():
    test_bayes_nash_rd()
    test_budget_controller()
    with tempfile.TemporaryDirectory(prefix="birch_arena_test_") as tmp:
        bin_path = _export_tiny_bin(tmp)
        test_native_search_all_algos(bin_path)
        test_multiturn_prefill(bin_path)
        test_arena_main_subprocess(bin_path)
    print("ok")


if __name__ == "__main__":
    main()

"""python/search.py end to end on the CPU with an untrained cs_tiny net: plain
and joint searches at self-play decisions, both sides' caches and the
rollouts through the real actor. Our copied cache rerun on the root must give
the root's log-probs; every search returns a legal policy and finite q; the
MMD checks are check_joint's.

    python tests/py/test_search.py
"""

import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from check_joint import check_closed_form, check_mmd, check_modes  # noqa: E402

from birch._ext import birch_env  # noqa: E402
from birch.eval.agents import subset  # noqa: E402
from birch.eval.search_h2h import split_teams  # noqa: E402
from birch.nets.causal_actor import CausalActor  # noqa: E402
from birch.nets.causal_net import SIZES, CausalPolicy  # noqa: E402
from birch.search import Search, SearchConfig  # noqa: E402

TEAMS = "teams/ladder/hank.txt"


def play(net, cfg, searches, B=4, seed=3):
    dev = torch.device("cpu")
    pool, games = split_teams(TEAMS, tempfile.mkdtemp(prefix="test_search_"))
    search = Search(net, [pool], dev, cfg, threads=2, amp=False)
    env = birch_env.SelfPlay(B, seed=seed, teams=[games], max_turns=100, shards=2, threads=2, state=net.c.state)
    env.set_keep_after(True)
    ours, theirs = CausalActor(net, B, dev, amp=False), CausalActor(net, B, dev, amp=False)
    obs = env.reset()
    done = worst = 0
    while done < searches:
        mine = (obs["battle"] % 2) == obs["player"]
        picks = np.zeros(len(obs["n"]), np.uint8)
        rows_t = np.flatnonzero(~mine)
        if len(rows_t):
            picks[rows_t] = theirs.act(subset(obs, rows_t))[0]
        rows = np.flatnonzero(mine)
        if len(rows):
            o = subset(obs, rows)
            _, logp, _ = ours.act(o)
            check = {}
            p, qs, lps = search.run(env, ours, o, logp, truth=done % 2 == 0, check=check)
            if "ours" in check:
                worst = max(worst, check["ours"])
            for i in range(len(rows)):
                n = int(o["n"][i])
                assert p[i] < n, "a pick past the choices"
                assert abs(float(lps[i, :n].exp().sum()) - 1) < 1e-3, "not a policy"
                assert qs[i] is None or (len(qs[i]) == n and np.isfinite(qs[i]).all())
            picks[rows] = p
            done += len(rows)
        obs = env.step(picks)
    return search, worst


def main():
    torch.manual_seed(1)
    net = CausalPolicy(SIZES["cs_tiny"]).eval()
    c = SearchConfig(joint=True)
    check_mmd(c)
    check_closed_form(c)
    check_modes(c)
    search, worst = play(net, SearchConfig(budget=16, reps=1, depth=2), 12)
    print("plain:", search.stats, f"max |logp - root| {worst:.5f}")
    assert search.stats["rollouts"] > 0 and worst < 1e-3
    for mode in ("per_type", "per_pair"):
        cfg = SearchConfig(joint=True, joint_mode=mode, types_a=2, types_b=2, joint_budget=32, rounds=2, depth=2)
        search, _ = play(net, cfg, 6)
        print(mode + ":", search.stats)
        assert search.stats["rollouts"] > 0
    print("ok")


if __name__ == "__main__":
    main()

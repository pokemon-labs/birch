"""Checks the matchup net (birch/rl/matchup.py) on a CPU:

    ~/oak/.venv/bin/python tests/py/test_matchup.py TEAM_FILE ...

- birch_env's `team_sets` for the pool: shapes and ranges, Hidden Power typed;
- M is antisymmetric (M(A, B) = -M(B, A)) and M(A, A) = 0, at both sizes;
- permuting slots 1-5 of a team leaves M unchanged, moving the lead doesn't;
- the moves' order within a set doesn't matter;
- the learner fits a known matchup over the real pool's sets (a rating
  plus a rock-paper-scissors term by the lead's species): its loss on
  fresh games falls well below log 2, toward the Bayes loss;
- the learner's state round-trips.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from birch._ext import birch_env  # noqa: E402
from birch.rl import matchup  # noqa: E402
from birch.rl.matchup import MOVES, SET_FIELDS, SPECIES, Matchup, MatchupNet  # noqa: E402

HIDDEN_POWER = 237  # hoenn's Move::HiddenPower (generic; the env types it)


def pool_sets(files):
    env = birch_env.SelfPlay(8, 1, teams=files, threads=2)
    sets = env.team_sets
    K = len(env.team_probs)
    assert birch_env.SET_FIELDS == SET_FIELDS
    assert sets.shape == (K, 6, SET_FIELDS) and sets.dtype == np.int16
    full = sets[..., SPECIES] > 0
    assert full[:, 0].all()
    assert (sets[~full] == 0).all()
    s = sets[full]
    assert (s[:, matchup.IVS:matchup.IVS + 6] <= 31).all() and (s[:, matchup.EVS:matchup.EVS + 6] <= 255).all()
    assert (s[:, matchup.STATS:matchup.STATS + 6] > 0).all()
    assert (s[:, MOVES] > 0).all() and not (s[:, MOVES:MOVES + 4] == HIDDEN_POWER).any()
    print(f"team_sets: {K} teams, {int(full.sum())} sets")
    return sets


def symmetry(sets):
    rng = np.random.default_rng(0)
    T = torch.from_numpy(sets)
    for size in ("tiny", "default"):
        torch.manual_seed(1)
        net = MatchupNet(matchup.SIZES[size]).eval()
        a = torch.from_numpy(rng.integers(0, len(sets), 64))
        b = torch.from_numpy(rng.integers(0, len(sets), 64))
        with torch.no_grad():
            m_ab, m_ba, m_aa = net(T, a, b), net(T, b, a), net(T, a, a)
        scale = m_ab.abs().max().item()
        assert scale > 1e-4, "an untrained net should still separate teams"
        assert torch.allclose(m_ab, -m_ba, atol=1e-5 * max(1, scale)), (m_ab + m_ba).abs().max()
        assert m_aa.abs().max().item() < 1e-5 * max(1, scale)

        # slots 1-5 are a set, the lead isn't; the moves' order doesn't matter
        perm = np.r_[0, 1 + rng.permutation(5)]
        swapped = sets.copy()
        swapped[:, 1:] = sets[:, perm[1:]]
        lead = sets.copy()
        lead[:, [0, 1]] = sets[:, [1, 0]]
        moves = sets.copy()
        moves[..., MOVES:MOVES + 4] = sets[..., MOVES:MOVES + 4][..., ::-1]
        with torch.no_grad():
            assert torch.allclose(net(torch.from_numpy(swapped), a, b), m_ab, atol=1e-5 * max(1, scale))
            assert torch.allclose(net(torch.from_numpy(moves), a, b), m_ab, atol=1e-5 * max(1, scale))
            assert not torch.allclose(net(torch.from_numpy(lead), a, b), m_ab, atol=1e-3 * scale)
        print(f"symmetry {size}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params, max |M| {scale:.3g}")


def learns(sets, iters=150, games=1024):
    """Ground truth: M*(A, B) = r(A) - r(B) + c (rps(A) vs rps(B)), with r
    a per-species rating summed over the team and rps the lead's species
    mod 3."""
    rng = np.random.default_rng(2)
    K = len(sets)
    rating = rng.normal(0, 0.15, matchup.SPECIES_N)
    r = rating[sets[..., SPECIES]].sum(1)
    rps = sets[:, 0, SPECIES] % 3
    beats = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]], np.float64)

    def truth(a, b):
        return 1 / (1 + np.exp(-(r[a] - r[b] + 1.5 * beats[rps[a], rps[b]])))

    def play(n):
        a, b = rng.integers(0, K, n), rng.integers(0, K, n)
        win = rng.random(n) < truth(a, b)
        return np.stack([a, b], 1).astype(np.int32), np.where(win, 1, -1).astype(np.int8)

    torch.manual_seed(3)
    m = Matchup("tiny", sets, "cpu", lr=3e-3)
    first = None
    for it in range(iters):
        team, result = play(games)
        stats = m.train(team, result, rng)
        if first is None:
            first = stats["matchup/before_net_loss"]
    team, result = play(20000)
    p = m.predict(team[:, 0], team[:, 1], ema=False)
    s = (result + 1) / 2
    loss = float(-(s * np.log(p) + (1 - s) * np.log(1 - p)).mean())
    q = truth(team[:, 0], team[:, 1])
    bayes = float(-(s * np.log(q) + (1 - s) * np.log(1 - q)).mean())
    print(f"learns: fresh-game loss {first:.4f} -> {loss:.4f} (log 2 = {np.log(2):.4f}, Bayes {bayes:.4f})")
    assert first > 0.68 and loss < bayes + 0.3 * (np.log(2) - bayes), (first, loss, bayes)
    return m


def round_trip(m, sets):
    m2 = Matchup("tiny", sets, "cpu")
    m2.load(m.state())
    a, b = np.arange(32), np.arange(32)[::-1]
    assert np.array_equal(m.predict(a, b), m2.predict(a, b))
    assert np.array_equal(m.predict(a, b, ema=False), m2.predict(a, b, ema=False))
    try:
        Matchup("default", sets, "cpu").load(m.state())
        raise AssertionError("loaded another size")
    except ValueError:
        pass
    print("round trip: ok")


def main():
    files = sys.argv[1:]
    if not files:
        sys.exit(__doc__)
    sets = pool_sets(files)
    symmetry(sets)
    m = learns(sets)
    round_trip(m, sets)
    print("all passed")


if __name__ == "__main__":
    main()

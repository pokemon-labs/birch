"""Stats on the self-play corpus, teams/selfplay/adv_ou_teams_showdown.txt, so
the numbers can always be had again, and a sandbox for new ones:

    python -m birch.corpus_stats [--top N]      print them
    python -i -m birch.corpus_stats --top 0     then stay in Python

The second leaves `teams` (from `load`) and `stats` (from `compute`) in the
session, with everything here. From other code, `from birch import
corpus_stats`. A stat is a function of the teams returning plain data (a
Counter when it counts something), added to STATS; `compute` gives a dict of
them all by name. Nothing here prints but `report`.

Build birch_teams first (birch/_ext/birch_teams.cpp).
"""

import argparse
import collections
import os

import numpy as np

from birch._ext import birch_teams

CORPUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "teams", "selfplay",
                      "adv_ou_teams_showdown.txt")


def load(path: str = CORPUS) -> list[dict]:
    teams, errors = birch_teams.load(path)
    if errors:
        raise ValueError(f"{len(errors)} teams don't parse, the first: {errors[0]}")
    return teams


def species(team: dict) -> list[str]:
    return [s["species"] for s in team["sets"]]


def all_sets(teams: list[dict]) -> list[dict]:
    """Every set in one flat list, each with its team's `folder` and `team`
    (its name) and its `slot` (0 the lead)."""
    return [{**s, "folder": t["folder"], "team": t["name"], "slot": i}
            for t in teams for i, s in enumerate(t["sets"])]


def sixes(teams: list[dict]) -> collections.Counter:
    """Teams per six: the species in any order, as a sorted tuple."""
    return collections.Counter(tuple(sorted(species(t))) for t in teams)


def led_sixes(teams: list[dict]) -> collections.Counter:
    """Teams per six with its lead: (lead, the other five sorted). Only the
    lead's order counts, as the back five's is just the export's."""
    return collections.Counter((species(t)[0], tuple(sorted(species(t)[1:]))) for t in teams)


def set_key(s: dict) -> tuple:
    """A set without its spread: (species, item, ability, sorted moves), a
    Hidden Power with its type. Nature, EVs, IVs, level, happiness don't count."""
    moves = [f"Hidden Power {s['hidden_power']}" if m == "Hidden Power" else m for m in s["moves"]]
    return s["species"], s["item"], s["ability"], tuple(sorted(moves))


def sets(teams: list[dict]) -> collections.Counter:
    """Teams per set_key (Species Clause: a team has at most one copy)."""
    return collections.Counter(set_key(s) for t in teams for s in t["sets"])


def stat_vector(s: dict) -> tuple:
    """The computed stats: (HP, Atk, Def, SpA, SpD, Spe)."""
    return tuple(s["stats"][k] for k in ("hp", "atk", "def", "spa", "spd", "spe"))


def set_spreads(teams: list[dict]) -> dict:
    """`sets` with what set_key leaves out: each set_key's stat_vectors, with
    teams per vector. Natures, EVs and IVs that give the same stats are one."""
    out = collections.defaultdict(collections.Counter)
    for t in teams:
        for s in t["sets"]:
            out[set_key(s)][stat_vector(s)] += 1
    return dict(out)


def unit(vectors) -> np.ndarray:
    """Stat vectors scaled to L2 norm 1 (rows), so a dot product is their
    cosine similarity."""
    v = np.asarray(vectors, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def variety(spreads: collections.Counter) -> float:
    """How far apart a set's spreads are: the angle, in degrees, whose cosine
    is the mean similarity of two different copies drawn at random, so spreads
    weigh by their counts and a lone oddity barely moves it. With m the mean
    unit vector over the n copies, the mean over all n^2 ordered pairs is
    m . m; dropping each copy's pairing with itself (similarity 1) gives
    (n m . m - 1) / (n - 1). 0 for a single copy."""
    n = spreads.total()
    if n < 2:
        return 0.0
    m = (np.array(list(spreads.values()))[:, None] * unit(list(spreads))).sum(0) / n
    return float(np.degrees(np.arccos(min(1.0, (n * (m @ m) - 1) / (n - 1)))))


def set_variety(teams: list[dict], min_copies: int = 20) -> dict:
    """Each set_key with at least `min_copies` copies and its `variety`, the
    most varied first. Few copies make variety noise."""
    v = {k: variety(c) for k, c in set_spreads(teams).items() if c.total() >= min_copies}
    return dict(sorted(v.items(), key=lambda kv: -kv[1]))


STATS = {"sixes": sixes, "led_sixes": led_sixes, "sets": sets, "set_spreads": set_spreads,
         "set_variety": set_variety}


def compute(teams: list[dict]) -> dict:
    return {name: stat(teams) for name, stat in STATS.items()}


def show(key) -> str:
    """A Counter's key as text: a tuple of names joined by " / ", a nested
    one's parts by " | "."""
    if isinstance(key, str):
        return key
    if all(isinstance(k, int) for k in key):
        return "/".join(map(str, key))
    if all(isinstance(k, str) for k in key):
        return " / ".join(key)
    return " | ".join(show(k) for k in key)


def report(stats: dict, top: int = 10):
    for name, value in stats.items():
        if isinstance(value, dict) and all(isinstance(v, float) for v in value.values()):
            print(f"{name}: {len(value):,} keys")
            for key, x in list(value.items())[:top]:
                print(f"  {x:7.3f}  {show(key)}")
            continue
        if isinstance(value, dict) and not isinstance(value, collections.Counter):
            # Counters by key: the biggest keys, each with its most common entry.
            inner = sum(len(c) for c in value.values())
            print(f"{name}: {len(value):,} keys, {inner:,} distinct entries under them")
            for key, c in sorted(value.items(), key=lambda kv: -kv[1].total())[:top]:
                entry, n = c.most_common(1)[0]
                print(f"  {c.total():5,}  {len(c):4,} entries, top {n:,} {show(entry)}  {show(key)}")
            continue
        if not isinstance(value, collections.Counter):
            print(f"{name}: {value}")
            continue
        once = sum(1 for n in value.values() if n == 1)
        print(f"{name}: {len(value):,} distinct of {value.total():,}, {once:,} seen once")
        for key, n in value.most_common(top):
            print(f"  {n:5,}  {show(key)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=10, help="the most common rows to print per stat")
    args = ap.parse_args()
    teams = load()
    stats = compute(teams)
    report(stats, args.top)

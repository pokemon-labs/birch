"""Stats on the self-play corpus, teams/selfplay/adv_ou_teams_showdown.txt, so
the numbers can always be had again, and a sandbox for new ones:

    python -m birch.corpus_stats [--top N]      print them
    python -i -m birch.corpus_stats --top 0     then stay in Python

The second leaves `teams` (from `load`, birch.Team objects) and `stats` (from
`compute`) in the session, with everything here. From other code, `from
birch import corpus_stats`. A stat is a function of the teams returning plain
data (a Counter when it counts something), added to STATS; `compute` gives a
dict of them all by name. Keys are display names. Nothing here prints but
`report`.
"""

import argparse
import collections
import itertools
import os

import numpy as np

import birch

CORPUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "teams", "selfplay",
                      "adv_ou_teams_showdown.txt")


def load(path: str = CORPUS) -> list:
    teams, errors = birch.load_teams(path)
    if errors:
        raise ValueError(f"{len(errors)} teams don't parse, the first: {errors[0]}")
    return teams


def species(team) -> list[str]:
    return [birch.species_name(s.species) for s in team.sets]


def all_sets(teams: list) -> list:
    """Every set in one flat list: `set` (a birch.Set), its team's `folder`
    and `team` (its name) and its `slot` (0 the lead)."""
    return [{"set": s, "folder": t.folder, "team": t.name, "slot": i}
            for t in teams for i, s in enumerate(t.sets)]


def sixes(teams: list) -> collections.Counter:
    """Teams per six: the species in any order, as a sorted tuple."""
    return collections.Counter(tuple(sorted(species(t))) for t in teams)


def led_sixes(teams: list) -> collections.Counter:
    """Teams per six with its lead: (lead, the other five sorted). Only the
    lead's order counts, as the back five's is just the export's."""
    return collections.Counter((species(t)[0], tuple(sorted(species(t)[1:]))) for t in teams)


def move_name(s, m: int) -> str:
    """A move's display name, Hidden Power with its type from the IVs."""
    if m == birch.move_id("Hidden Power"):
        return "Hidden Power " + birch.type_name(birch.move_table.type[birch.hidden_power(s.ivs).move])
    return birch.move_name(m)


def set_key(s) -> tuple:
    """A set without its spread: (species, item, ability, sorted moves), a
    Hidden Power with its type. Nature, EVs, IVs, level, happiness don't count."""
    moves = [move_name(s, m) for m in s.moves if m]
    return (birch.species_name(s.species), birch.item_name(s.item), birch.ability_name(s.ability),
            tuple(sorted(moves)))


def sets(teams: list) -> collections.Counter:
    """Teams per set_key (Species Clause: a team has at most one copy)."""
    return collections.Counter(set_key(s) for t in teams for s in t.sets)


def stat_vector(s) -> tuple:
    """The computed stats: (HP, Atk, Def, SpA, SpD, Spe)."""
    st = birch.calc_stats(s.species, s.nature, s.ivs, s.evs, s.level)
    return st.hp, st.atk, st.def_, st.spa, st.spd, st.spe


def set_spreads(teams: list) -> dict:
    """`sets` with what set_key leaves out: each set_key's stat_vectors, with
    teams per vector. Natures, EVs and IVs that give the same stats are one."""
    out = collections.defaultdict(collections.Counter)
    for t in teams:
        for s in t.sets:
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


def set_variety(teams: list, min_copies: int = 20) -> dict:
    """Each set_key with at least `min_copies` copies and its `variety`, the
    most varied first. Few copies make variety noise."""
    v = {k: variety(c) for k, c in set_spreads(teams).items() if c.total() >= min_copies}
    return dict(sorted(v.items(), key=lambda kv: -kv[1]))


def six_weights(teams: list) -> list[float]:
    """Each team's weight, 1 / the teams with its six, so a six counts once in
    all however many variants of it the corpus holds, and they all still
    show their sets."""
    copies = sixes(teams)
    return [1 / copies[tuple(sorted(species(t)))] for t in teams]


def pair_tables(teams: list, min_copies: float = 10, keys: list | None = None, alpha: float = 1) -> dict:
    """Weighted co-occurrence of the set_keys with at least `min_copies`
    weighted copies (or of `keys`), as K x K arrays, with `alpha` pseudocounts
    pulling a log ratio to 0 when its counts are small:

    - `count`: teams with both sets;
    - `chance`: the count if the sets were independent;
    - `base`: the count if the two species' co-occurrence is what it is, and
      each picks its set independently of the other;
    - `pmi`: log(count / chance), shrunk;
    - `surplus`: log(count / base), shrunk. Unshrunk that's exactly the pair's
      PMI minus its species' PMI;
    - `other`: the pair's species differ, the only pairs that can meet.
    """
    weights = six_weights(teams)
    copies, species_copies = collections.Counter(), collections.Counter()
    for t, w in zip(teams, weights):
        for s in t.sets:
            copies[set_key(s)] += w
            species_copies[birch.species_name(s.species)] += w
    if keys is None:
        keys = sorted(k for k, n in copies.items() if n >= min_copies)
    index = {k: i for i, k in enumerate(keys)}
    count = np.zeros((len(keys), len(keys)))
    species_pairs = collections.Counter()
    for t, w in zip(teams, weights):
        for a, b in itertools.combinations(t.sets, 2):
            species_pairs[frozenset((birch.species_name(a.species), birch.species_name(b.species)))] += w
            i, j = index.get(set_key(a)), index.get(set_key(b))
            if i is not None and j is not None:
                count[i, j] += w
                count[j, i] += w
    n = np.array([copies[k] for k in keys])
    # The share of its species' copies each set has.
    share = n / np.maximum([species_copies[k[0]] for k in keys], 1e-9)
    between = np.array([[species_pairs[frozenset((a[0], b[0]))] for b in keys] for a in keys])
    chance = np.outer(n, n) / sum(weights)
    base = between * np.outer(share, share)
    return {"keys": keys, "copies": n, "count": count, "chance": chance, "base": base,
            "pmi": np.log((count + alpha) / (chance + alpha)),
            "surplus": np.log((count + alpha) / (base + alpha)),
            "other": np.array([[a[0] != b[0] for b in keys] for a in keys])}


def pairs_of(tables: dict, values: np.ndarray, mask: np.ndarray) -> dict:
    """{(set_key, set_key): value} over `mask`'s upper triangle, the highest first."""
    keys = tables["keys"]
    i, j = np.nonzero(np.triu(mask, 1))
    order = np.argsort(-values[i, j], kind="stable")
    return {(keys[i[o]], keys[j[o]]): float(values[i[o], j[o]]) for o in order}


def split_surplus(teams: list, min_copies: float = 10) -> tuple:
    """The tables, and `surplus` from my_teams and from the other folders
    alone, over the same sets: my_teams is one builder's."""
    tables = pair_tables(teams, min_copies)
    mine = [t for t in teams if t.folder == "my_teams"]
    rest = [t for t in teams if t.folder != "my_teams"]
    return tables, pair_tables(mine, keys=tables["keys"])["surplus"], pair_tables(rest, keys=tables["keys"])["surplus"]


def synergy(teams: list, min_copies: float = 10) -> dict:
    """Set pairs by how much more they meet than their species' pairing
    predicts, in both halves of the corpus: the smaller surplus of the two,
    the highest first, for pairs where both are positive."""
    tables, mine, rest = split_surplus(teams, min_copies)
    return pairs_of(tables, np.minimum(mine, rest), tables["other"] & (mine > 0) & (rest > 0))


def anti_synergy(teams: list, min_copies: float = 10) -> dict:
    """`synergy`'s opposite: pairs meeting less than their species' pairing
    predicts in both halves, the nearest to 0 of the two, the strongest first
    (as a positive number)."""
    tables, mine, rest = split_surplus(teams, min_copies)
    return pairs_of(tables, np.minimum(-mine, -rest), tables["other"] & (mine < 0) & (rest < 0))


def teammate_similarity(tables: dict, i: int, j: int, rows: np.ndarray) -> float:
    """Cosine of two sets' teammate profiles (`rows`, positive PMI), leaving
    out both sets' species, which only one of them can team with."""
    keep = np.array([k[0] not in (tables["keys"][i][0], tables["keys"][j][0]) for k in tables["keys"]])
    a, b = rows[i][keep], rows[j][keep]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0 else 0.0


def avoiding_pairs(teams: list, min_copies: float = 10, min_chance: float = 3) -> tuple:
    """Pairs of different species that meet less than chance, where chance is
    high enough for that to mean something: (tables, {(i, j): cosine})."""
    tables = pair_tables(teams, min_copies)
    rows = np.maximum(tables["pmi"], 0)
    mask = tables["other"] & (tables["chance"] >= min_chance) & (tables["count"] < tables["chance"])
    i, j = np.nonzero(np.triu(mask, 1))
    return tables, {(a, b): teammate_similarity(tables, a, b, rows) for a, b in zip(i.tolist(), j.tolist())}


def substitutes(teams: list, min_copies: float = 10) -> dict:
    """Pairs that avoid each other but keep the same company: the same job,
    done once. By the cosine of their teammates, the highest first."""
    tables, sim = avoiding_pairs(teams, min_copies)
    keys = tables["keys"]
    return dict(sorted((((keys[i], keys[j]), c) for (i, j), c in sim.items()), key=lambda kv: -kv[1]))


def clashes(teams: list, min_copies: float = 10) -> dict:
    """Pairs that avoid each other and keep different company (teammate cosine
    under the median of the avoiding pairs): different archetypes. By -PMI, the
    strongest first."""
    tables, sim = avoiding_pairs(teams, min_copies)
    keys, cut = tables["keys"], np.median(list(sim.values()))
    out = {(keys[i], keys[j]): -float(tables["pmi"][i, j]) for (i, j), c in sim.items() if c < cut}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


STATS = {"sixes": sixes, "led_sixes": led_sixes, "sets": sets, "set_spreads": set_spreads,
         "set_variety": set_variety, "synergy": synergy, "anti_synergy": anti_synergy,
         "substitutes": substitutes, "clashes": clashes}


def compute(teams: list) -> dict:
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
    if len(key) == 2 and all(isinstance(k, tuple) for k in key):
        return "  +  ".join(show(k) for k in key)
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

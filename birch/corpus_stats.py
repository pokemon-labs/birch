"""Stats on the self-play corpus, teams/selfplay/adv_ou_teams_showdown.txt, so
the numbers can always be had again:

    python -m birch.corpus_stats [--top N]

Each stat is a function of the teams from `load`; each report prints one.
Build birch_teams first (birch/_ext/birch_teams.cpp).
"""

import argparse
import collections
import os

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


def sixes(teams: list[dict]) -> collections.Counter:
    """Teams per six: the species in any order, as a sorted tuple."""
    return collections.Counter(tuple(sorted(species(t))) for t in teams)


def led_sixes(teams: list[dict]) -> collections.Counter:
    """Teams per six with its lead: (lead, the other five sorted). Only the
    lead's order counts, as the back five's is just the export's."""
    return collections.Counter((species(t)[0], tuple(sorted(species(t)[1:]))) for t in teams)


def report_counts(title: str, counts: collections.Counter, show, top: int):
    total = sum(counts.values())
    once = sum(1 for n in counts.values() if n == 1)
    print(f"{title}: {len(counts):,} distinct of {total:,} teams, {once:,} seen once")
    for key, n in counts.most_common(top):
        print(f"  {n:5,}  {show(key)}")


def report_sixes(teams: list[dict], top: int):
    report_counts("Sixes, unordered", sixes(teams), " / ".join, top)
    report_counts("Sixes, with lead", led_sixes(teams), lambda k: f"{k[0]} | {' / '.join(k[1])}", top)


REPORTS = [report_sixes]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=10, help="the most common rows to print per stat")
    args = ap.parse_args()
    teams = load()
    for report in REPORTS:
        report(teams, args.top)


if __name__ == "__main__":
    main()

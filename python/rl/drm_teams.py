"""Team files for the DRM fine-tune (python/rl/drm.py, draft 2026-11-08).

    ~/oak/.venv/bin/python -m birch.rl.drm_teams --licensed teams/cringe.txt \
        --corpus teams/selfplay/adv_ou_teams_showdown.txt --out runs/drm_teams [--reorders 4 --per_team 24]

Writes two Showdown-export files (hoenn's parse_teams format) into --out:

  - licensed.txt: every licensed team `reorders` times, the first copy in
    its own order, the rest with the six sets shuffled. Each copy is parsed
    on its own, so hoenn draws a fresh gender for each set that doesn't
    state one (Showdown draws genders per battle too, and the request shows
    them): the net must not key on the lead or on gender.
  - perturbed.txt: near misses, `per_team` per licensed team, each 1-3 edits
    away (EDITS below): a move, the item, the ability, the nature, an EV
    spread, a set swapped for a corpus set or for another licensed team's
    set, or a set dropped. These teach the net to check the whole team,
    not to answer "jank-looking team => play".

Which teams count as licensed is decided in drm.py from what the net sees
(the request's own-side fields), not from the file: a near miss that edits
nothing visible (Hardy -> Docile, a corpus team equal to a licensed one)
counts as licensed there. Edits avoid Hidden Power so the IVs stay
consistent (hoenn rejects a Hidden Power type that doesn't match them).
"""

import argparse
import os
import random
import re

STATS = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
NATURES = ("Hardy", "Lonely", "Brave", "Adamant", "Naughty", "Bold", "Docile", "Relaxed", "Impish", "Lax",
           "Timid", "Hasty", "Serious", "Jolly", "Naive", "Modest", "Mild", "Quiet", "Bashful", "Rash",
           "Calm", "Gentle", "Sassy", "Careful", "Quirky")
NEUTRAL = {"Hardy", "Docile", "Serious", "Bashful", "Quirky"}


class Mon:
    """One set, kept as its lines with the fields an edit touches parsed."""

    def __init__(self, lines):
        head = lines[0]
        self.item = None
        if " @ " in head:
            head, self.item = head.split(" @ ", 1)
            self.item = self.item.strip()
        self.name = head.strip()  # "Nick (Species) (M)", "Species (F)" or "Species"
        name = re.sub(r"\s*\((M|F)\)\s*$", "", self.name)
        m = re.search(r"\(([^()]+)\)\s*$", name)
        self.species = (m.group(1) if m else name).strip()
        self.ability = self.nature = None
        self.evs = None  # {stat: n} if there's an EVs line
        self.moves = []
        self.extra = []  # Shiny, IVs, Level, Happiness...: kept as they are
        for line in lines[1:]:
            s = line.strip()
            if s.startswith("Ability:"):
                self.ability = s[len("Ability:"):].strip()
            elif s.startswith("EVs:"):
                self.evs = {}
                for part in s[len("EVs:"):].split("/"):
                    n, stat = part.split()
                    self.evs[stat] = int(n)
            elif s.endswith(" Nature"):
                self.nature = s[:-len(" Nature")].strip()
            elif s.startswith("-"):
                self.moves.append(s[1:].strip())
            elif s:
                self.extra.append(s)

    def copy(self):
        m = Mon.__new__(Mon)
        m.__dict__ = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v)
                      for k, v in self.__dict__.items()}
        return m

    def text(self):
        out = [self.name + (f" @ {self.item}" if self.item else "")]
        if self.ability:
            out.append(f"Ability: {self.ability}")
        out += [e for e in self.extra if not e.startswith("IVs:")]
        if self.evs:
            out.append("EVs: " + " / ".join(f"{self.evs[s]} {s}" for s in STATS if self.evs.get(s)))
        if self.nature:
            out.append(f"{self.nature} Nature")
        out += [e for e in self.extra if e.startswith("IVs:")]
        out += [f"- {m}" for m in self.moves]
        return "\n".join(out)


def read_teams(path):
    """[(name, [Mon])] from a file of "=== [format] name ===" headers."""
    teams, name, block, mons = [], None, [], []

    def flush_mon():
        if block:
            mons.append(Mon(list(block)))
            block.clear()

    def flush_team():
        flush_mon()
        if name is not None and mons:
            teams.append((name, list(mons)))
        mons.clear()

    with open(path) as f:
        for line in f:
            s = line.rstrip("\n").rstrip()
            t = s.strip()
            if t.startswith("===") and t.endswith("===") and len(t) >= 6:
                flush_team()
                name = t[3:-3].strip()
            elif name is None:
                continue
            elif not t:
                flush_mon()
            else:
                block.append(t)
    flush_team()
    return teams


def write_teams(path, teams):
    with open(path, "w") as f:
        for name, mons in teams:
            f.write(f"=== [gen3ou] {name} ===\n\n")
            f.write("\n\n".join(m.text() for m in mons))
            f.write("\n\n")


class Pools:
    """What the edits draw from: sets by species, and the moves, items and
    abilities seen per species and overall."""

    def __init__(self, corpus, licensed):
        self.corpus_sets = [m for _, mons in corpus for m in mons]
        self.licensed_sets = [(i, m) for i, (_, mons) in enumerate(licensed) for m in mons]
        self.moves, self.abilities = {}, {}
        self.items = set()
        for m in self.corpus_sets + [m for _, m in self.licensed_sets]:
            self.moves.setdefault(m.species, set()).update(x for x in m.moves if not is_hp(x))
            if m.ability:
                self.abilities.setdefault(m.species, set()).add(m.ability)
            if m.item:
                self.items.add(m.item)
        self.all_moves = sorted(set().union(*self.moves.values()))
        self.items = sorted(self.items)


def is_hp(move):
    return move.lower().startswith("hidden power")


def edit_move(mons, rng, pools, team_index):
    m = rng.choice(mons)
    slots = [i for i, x in enumerate(m.moves) if not is_hp(x)]
    if not slots:
        return False
    have = set(m.moves)
    options = sorted(pools.moves.get(m.species, set()) - have) or [x for x in pools.all_moves if x not in have]
    if not options:
        return False
    m.moves[rng.choice(slots)] = rng.choice(options)
    return True


def edit_item(mons, rng, pools, team_index):
    m = rng.choice(mons)
    options = [x for x in pools.items if x != m.item]
    m.item = rng.choice(options)
    return True


def edit_ability(mons, rng, pools, team_index):
    m = rng.choice(mons)
    options = sorted(pools.abilities.get(m.species, set()) - {m.ability})
    if not options:
        return False
    m.ability = rng.choice(options)
    return True


def edit_nature(mons, rng, pools, team_index):
    m = rng.choice(mons)
    old = m.nature or "Hardy"
    options = [n for n in NATURES if n != old and not (n in NEUTRAL and old in NEUTRAL)]
    m.nature = rng.choice(options)
    return True


def edit_evs(mons, rng, pools, team_index):
    """Moves 64-252 EVs from one stat to another (at least 8 stat points at
    level 100, so the request shows it)."""
    m = rng.choice(mons)
    evs = dict(m.evs or {})
    src = [s for s in STATS if evs.get(s, 0) >= 64]
    if not src:
        return False
    a = rng.choice(src)
    dst = [s for s in STATS if s != a and evs.get(s, 0) <= 252 - 64]
    if not dst:
        return False
    b = rng.choice(dst)
    room = min(evs[a], 252 - evs.get(b, 0)) // 4 * 4
    amount = rng.randrange(64, room + 1, 4)
    evs[a] -= amount
    evs[b] = evs.get(b, 0) + amount
    m.evs = evs
    return True


def _swap_in(mons, rng, new):
    on = {x.species for x in mons}
    i = rng.randrange(len(mons))
    if new.species in on - {mons[i].species}:
        return False
    mons[i] = new.copy()
    return True


def edit_corpus_set(mons, rng, pools, team_index):
    return _swap_in(mons, rng, rng.choice(pools.corpus_sets))


def edit_licensed_set(mons, rng, pools, team_index):
    """Another licensed team's set: a team stitched from licensed sets is
    still not a licensed team."""
    others = [m for i, m in pools.licensed_sets if i != team_index]
    return bool(others) and _swap_in(mons, rng, rng.choice(others))


def edit_drop(mons, rng, pools, team_index):
    if len(mons) <= 1:
        return False
    mons.pop(rng.randrange(len(mons)))
    return True


EDITS = {  # edit: weight
    edit_move: 0.25, edit_item: 0.15, edit_ability: 0.05, edit_nature: 0.08, edit_evs: 0.12,
    edit_corpus_set: 0.15, edit_licensed_set: 0.15, edit_drop: 0.05,
}


def perturb(mons, rng, pools, team_index, edits):
    mons = [m.copy() for m in mons]
    done, tries = 0, 0
    fns, weights = list(EDITS), list(EDITS.values())
    while done < edits and tries < 50:
        tries += 1
        done += bool(rng.choices(fns, weights)[0](mons, rng, pools, team_index))
    rng.shuffle(mons)
    return mons if done else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--licensed", nargs="+", required=True)
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reorders", type=int, default=4, help="copies of each licensed team (the first unshuffled)")
    ap.add_argument("--per_team", type=int, default=24, help="near misses per licensed team")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    licensed = [t for p in a.licensed for t in read_teams(p)]
    corpus = [t for p in a.corpus for t in read_teams(p)]
    pools = Pools(corpus, licensed)
    os.makedirs(a.out, exist_ok=True)

    lic = []
    for i, (name, mons) in enumerate(licensed):
        for r in range(a.reorders):
            order = list(mons)
            if r:
                rng.shuffle(order)
            lic.append((f"lic{i}_r{r} {name}", order))
    write_teams(os.path.join(a.out, "licensed.txt"), lic)

    pert = []
    for i, (name, mons) in enumerate(licensed):
        for j in range(a.per_team):
            edits = rng.choices((1, 2, 3), (0.6, 0.3, 0.1))[0]
            new = perturb(mons, rng, pools, i, edits)
            if new is not None:
                pert.append((f"pert{i}_{j} {name}", new))
    write_teams(os.path.join(a.out, "perturbed.txt"), pert)
    print(f"{len(licensed)} licensed teams -> {len(lic)} copies in licensed.txt; {len(pert)} near misses in "
          f"perturbed.txt; corpus {len(corpus)} teams")


if __name__ == "__main__":
    main()

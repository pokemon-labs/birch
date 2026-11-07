"""Checks the top level `birch` (python/_ext/core.cpp, fields.hpp):

    ~/oak/.venv/bin/python tests/py/test_core.py

- load_teams / parse_teams: a small file's fields, with the header split, the
  defaults filled in and a Hidden Power's type read from the IVs; a bad team
  lands in `errors`; the corpus: every team parses, six sets each, and the
  folder counts match teams/selfplay/README.md;
- fields: reads and writes in place through nested structs and arrays, a
  value a field (or bitfield) can't hold raises and leaves it as it was, a
  reference keeps its battle alive, copies and bytes round-trip;
- a battle steps with init_battle, choices and update;
- names both ways, ambiguous display names refused, and each table equal to
  its human lookup.
"""

import copy
import collections
import os

import numpy as np

import birch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")

SMALL = """=== [gen3ou] folder/a/b ===

Nick (Salamence) (M) @ Choice Band
Ability: Intimidate
EVs: 4 HP / 252 Atk / 252 Spe
Jolly Nature
Tera Type: Fire
- Hidden Power [Flying]
- Earthquake

Snorlax
Ability: Immunity
- Return

=== no header fields ===

Skarmory @ Leftovers
Ability: Keen Eye
IVs: 0 Atk
- Hidden Power
- Spikes

=== [gen3ou] bad ===

Notamon
Ability: Intimidate
- Earthquake
"""


def hp_type(s):
    return birch.type_name(birch.move_table.type[birch.hidden_power(s.ivs).move])


def teams():
    teams, errors = birch.parse_teams(SMALL)
    assert len(teams) == 2 and len(errors) == 1, (teams, errors)
    assert "notamon" in errors[0], errors

    t = teams[0]
    assert (t.format, t.folder, t.name) == ("gen3ou", "folder", "a/b"), t
    mence, lax = t.sets
    assert birch.species_name(mence.species) == "Salamence" and birch.item_name(mence.item) == "Choice Band"
    assert birch.ability_name(mence.ability) == "Intimidate" and birch.nature_name(mence.nature) == "Jolly"
    assert [birch.move_name(m) for m in mence.moves] == ["Hidden Power", "Earthquake", "", ""]
    assert hp_type(mence) == "Flying"
    assert mence.evs == birch.Stats(hp=4, atk=252, spe=252)
    assert mence.ivs.spe == 31 and mence.ivs.hp == 30, mence.ivs
    st = birch.calc_stats(mence.species, mence.nature, mence.ivs, mence.evs, mence.level)
    assert (st.hp, st.atk, st.def_, st.spa, st.spd, st.spe) == (331, 368, 195, 229, 195, 328), st
    assert lax.item == 0 and birch.nature_name(lax.nature) == "Hardy"
    assert lax.level == 100 and lax.happiness == 255 and lax.hp is None

    t = teams[1]
    assert (t.format, t.folder, t.name) == ("", "", "no header fields"), t
    assert t.sets[0].ivs.atk == 0 and hp_type(t.sets[0]) == "Dragon"

    teams, errors = birch.load_teams(os.path.join(ROOT, "teams", "selfplay", "adv_ou_teams_showdown.txt"))
    assert not errors, errors[:5]
    assert len(teams) == 4863, len(teams)
    assert all(t.format == "gen3ou" and len(t.sets) == 6 for t in teams)
    folders = collections.Counter(t.folder for t in teams)
    assert folders == dict(my_teams=2862, collected=1423, qualified=296, candidate_pastes=168, pokepastes=114), folders
    return teams


def raises(error, f):
    try:
        f()
    except error:
        return
    raise AssertionError(f"no {error.__name__}")


def fields(pool):
    b = birch.init_battle(1, pool[0].sets, pool[1].sets)
    assert b.valid() and b.turn == 0 and len(b.bytes()) == 736
    side = b.sides[0]
    p = side.pokemon[0]
    p.hp = 5
    assert b.sides[0].pokemon[0].hp == 5  # a reference, not a copy
    p.moves[1].pp = 3
    assert b.sides[0].pokemon[0].moves[1].pp == 3

    v = side.active.volatiles
    v.confusion = 5  # a 3-bit field
    for bad in (8, -1, 300):
        raises(ValueError, lambda: setattr(v, "confusion", bad))
    assert v.confusion == 5
    v.locked_move = birch.move_id("Outrage")  # a 9-bit enum field
    assert birch.move_name(b.sides[0].active.volatiles.locked_move) == "Outrage"
    raises(ValueError, lambda: setattr(v, "locked_move", 1 << 9))
    raises(TypeError, lambda: setattr(v, "truant", 3))
    raises(TypeError, lambda: setattr(p, "stats", [1, 2, 3, 4, 5, 6]))
    p.stats = birch.Stats(1, 2, 3, 4, 5, 6)
    assert b.sides[0].pokemon[0].stats.spd == 6

    side.order = [2, 1, 3, 4, 5, 6]
    assert list(b.sides[0].order) == [2, 1, 3, 4, 5, 6] and b.sides[0].order[-1] == 6
    raises(ValueError, lambda: setattr(side, "order", [1, 2]))
    raises(ValueError, lambda: setattr(side, "order", [1, 2, 3, 4, 5, 256]))
    assert list(b.sides[0].order) == [2, 1, 3, 4, 5, 6]  # a failed write changes nothing
    raises(IndexError, lambda: side.pokemon[6])
    assert side.get(1) == side.pokemon[1]

    raw = b.bytes()
    c = b.copy()
    c.turn = 9
    assert b.turn == 0 and birch.Battle(raw) == b and c != b
    assert copy.deepcopy(b) == b
    s = pool[0].sets[0]
    s2 = copy.copy(s)
    s2.level = 50
    assert s.level == 100

    del b, c
    assert side.pokemon[0].hp == 5  # the Side kept its battle alive
    assert birch.Battle.fields == ("sides", "rng", "turn", "field", "request")
    raises(ValueError, lambda: birch.Battle(raw[:-1]))


def steps(pool):
    b = birch.init_battle(7, pool[2].sets, pool[3].sets)
    r = birch.update(b, birch.Choice.pass_(), birch.Choice.pass_())
    assert b.turn == 1 and not r.over and r.p1 == r.p2 == 1
    for _ in range(300):
        c1, c2 = birch.choices(b, 0), birch.choices(b, 1)
        assert c1 and c2 and all(birch.choice_label(b, 0, c).split()[0] in ("move", "switch", "pass") for c in c1)
        r = birch.update(b, c1[-1], c2[0])
        assert b.valid()
        if r.over:
            break
    assert r.over, "no result in 300 steps"
    raises(ValueError, lambda: birch.update(birch.init_battle(1, pool[0].sets, pool[1].sets),
                                            birch.Choice.move(1), birch.Choice.pass_()))


def names_and_tables():
    for kind, n in (("species", birch.SPECIES), ("move", birch.MOVES), ("ability", birch.ABILITIES),
                    ("type", birch.TYPES), ("nature", birch.NATURES)):
        name, id_ = getattr(birch, kind + "_name"), getattr(birch, kind + "_id")
        for i in range(1 if kind in ("species", "move", "ability") else 0, n):
            if name(i) in ("Nidoran♀", "Nidoran♂", "???"):  # "nidoran" twice, and no ID: their own IDs find them
                continue
            assert name(id_(name(i))) == name(i), (kind, i, name(i))  # typed Hidden Powers share a name
    assert birch.species_id("Nidoran-F") != birch.species_id("nidoranm")
    raises(KeyError, lambda: birch.species_id("nidoran"))
    assert birch.move_id("Feint Attack") == birch.move_id("Faint Attack")
    assert birch.item_name(birch.item_id("choiceband")) == "Choice Band"
    assert birch.type_name(birch.type_id("Mystery")) == "???"

    m, s = birch.move_table, birch.species_table
    for i in range(1, birch.MOVES):
        d = birch.move_data(i)
        assert (m.bp[i], m.type[i], m.accuracy[i], m.effect[i], m.priority[i]) == (
            d.bp, d.type, d.accuracy, d.effect, d.priority), i
    for i in range(1, birch.SPECIES):
        d = birch.species_data(i)
        st = d.stats
        assert list(s.base_stats[i]) == [st.hp, st.atk, st.def_, st.spe, st.spa, st.spd], i
        assert list(s.types[i]) == list(d.types) and list(s.abilities[i]) == list(d.abilities), i
    for a in range(birch.TYPES):
        for d in range(birch.TYPES):
            assert birch.effectiveness_table[a, d] == birch.effectiveness(a, d)
    assert not m.bp.flags.writeable and np.all(m.bp[0] == 0)
    raises(ValueError, lambda: birch.move_data(0))


pool = teams()
fields(pool)
steps(pool)
names_and_tables()
print("ok")

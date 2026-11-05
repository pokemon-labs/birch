"""Checks birch_teams.load (birch/_ext/birch_teams.cpp):

    ~/oak/.venv/bin/python tests/py/test_birch_teams.py

- a small file's fields, with the header split, the defaults filled in and a
  Hidden Power's type read from the IVs; a bad team lands in `errors`;
- the corpus: every team parses, six sets each, and the folder counts match
  teams/selfplay/README.md.
"""

import collections
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from birch._ext import birch_teams  # noqa: E402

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


def small():
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write(SMALL)
        f.flush()
        teams, errors = birch_teams.load(f.name)
    assert len(teams) == 2 and len(errors) == 1, (teams, errors)
    assert "notamon" in errors[0], errors

    t = teams[0]
    assert (t["format"], t["folder"], t["name"]) == ("gen3ou", "folder", "a/b"), t
    mence, lax = t["sets"]
    assert mence["species"] == "Salamence" and mence["item"] == "Choice Band"
    assert mence["ability"] == "Intimidate" and mence["nature"] == "Jolly"
    assert mence["moves"] == ["Hidden Power", "Earthquake"] and mence["hidden_power"] == "Flying"
    assert mence["evs"] == dict(hp=4, atk=252, **{"def": 0}, spa=0, spd=0, spe=252)
    assert mence["ivs"]["spe"] == 31 and mence["ivs"]["hp"] == 30, mence["ivs"]
    assert tuple(mence["stats"].values()) == (331, 368, 195, 229, 195, 328), mence["stats"]
    assert lax["item"] == "" and lax["nature"] == "Hardy" and lax["hidden_power"] is None
    assert lax["level"] == 100 and lax["happiness"] == 255

    t = teams[1]
    assert (t["format"], t["folder"], t["name"]) == ("", "", "no header fields"), t
    assert t["sets"][0]["ivs"]["atk"] == 0 and t["sets"][0]["hidden_power"] == "Dragon"


def corpus():
    teams, errors = birch_teams.load(os.path.join(ROOT, "teams", "selfplay", "adv_ou_teams_showdown.txt"))
    assert not errors, errors[:5]
    assert len(teams) == 4863, len(teams)
    assert all(t["format"] == "gen3ou" and len(t["sets"]) == 6 for t in teams)
    folders = collections.Counter(t["folder"] for t in teams)
    assert folders == dict(my_teams=2862, collected=1423, qualified=296, candidate_pastes=168, pokepastes=114), folders


small()
corpus()
print("ok")

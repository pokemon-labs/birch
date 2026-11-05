"""Checks birch/play/team_request.py and Bot's chat side of --team-request:

    python tests/py/test_team_request.py

- find_link takes real links only, and the first one;
- read_team and pack: nicknames gone, Hidden Power and spreads kept, the
  packed text free of anything the paste wrote; bad pastes raise and garbage
  never crashes the parser;
- Proffered: FIFO, repeat, the file over a restart;
- Bot: a spectator's link is ignored, the foe's is taken, what's said in chat
  never quotes the paste, /vtm's popups accept and refuse, tries are capped.
"""

import asyncio
import os
import random
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from birch.play import team_request as tr  # noqa: E402

SET = """{nick}{species} @ Leftovers
Ability: {ability}
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Hidden Power [Ice]
- Toxic
- Protect
- Rest
"""
SIX = [("Snorlax", "Immunity"), ("Skarmory", "Keen Eye"), ("Blissey", "Natural Cure"),
       ("Mr. Mime", "Soundproof"), ("Nidoran-F", "Poison Point"), ("Farfetch'd", "Keen Eye")]
PASTE = "\r\n\r\n".join(SET.format(nick="/ban x|]evil (" if i == 0 else "", species=s + (")" if i == 0 else ""),
                                   ability=a).replace("\n", "\r\n") for i, (s, a) in enumerate(SIX))


def links():
    assert tr.find_link("try https://pokepast.es/AbC123 and https://pokepast.es/def") == "abc123"
    assert tr.find_link("pokepast.es/5c46f9ec443664cb.") == "5c46f9ec443664cb"
    assert tr.find_link("http://www.pokepast.es/abc/raw") == "abc"
    for bad in ("notpokepast.es/abc", "https://pokepast.es.evil.com/abc", "https://pokepast.es/xyz",
                "https://pokepast.es/abcxyz", "https://pokepast.es/", "hello"):
        assert tr.find_link(bad) is None, bad


def parse():
    sets = tr.read_team(PASTE, "gen3ou")
    packed = tr.pack(sets)
    assert "evil" not in packed and "ban" not in packed and "\n" not in packed, packed
    first = packed.split("]")[0].split("|")
    assert first[:6] == ["Snorlax", "", "Leftovers", "Immunity", "HiddenPowerIce,Toxic,Protect,Rest", "Careful"], first
    assert first[6] == "252,,4,,252," and first[8], first  # Hidden Power's IVs
    assert tr.spread({"hp": 31, "atk": 0, "def": 31, "spa": 31, "spd": 31, "spe": 31}, 31) == ",0,,,,"
    assert len(first) == 12 and packed.count("]") == 5
    assert packed.split("]")[3].startswith("MrMime||") and packed.split("]")[4].startswith("NidoranF||")
    assert len(tr.read_team("\n\n".join(PASTE.split("\r\n\r\n")[:5]), "gen3ou")) == 5  # no size rule
    assert len(tr.read_team("Magikarp\nAbility: Swift Swim\n- Splash\n", "gen3ou")) == 1  # nor taste
    assert len(tr.read_team(PASTE + "\n\n=== two ===\n\nMagikarp\n- Splash\n", "gen3ou")) == 6  # the first team
    for bad in ("", "Notamon\n- Tackle\n"):
        try:
            tr.read_team(bad, "gen3ou")
        except tr.TeamError:
            continue
        raise AssertionError(bad)
    rng = random.Random(0)
    pieces = ["\n", "\n\n", "@", " @ ", "(", ")", "===", "- ", "Ability: ", "EVs: ", "IVs: ", "Level: ", "Happiness: ",
              "999999999999", "/", "Snorlax", "Hidden Power [", "]", "\0", "é", "\xff", "Nature", "(M)", ":"]
    for _ in range(3000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 40)))
        try:
            tr.read_team(text, "gen3ou")
        except tr.TeamError:
            pass


def queue():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p.tsv")
        q = tr.Proffered(path, 2)
        assert q.add("a", "aa", "A") == 0 and q.add("b", "bb", "B") == 1
        q.played("some pool team")
        q.played("paste aa")
        assert q.head()["name"] == "paste aa" and q.head()["left"] == 1
        q2 = tr.Proffered(path, 2)
        assert q2.head()["left"] == 1
        q2.played("paste aa")
        assert q2.head()["name"] == "paste bb" and q2.head()["left"] == 2


def bot():
    from birch.play import showdown
    B = showdown.Bot

    async def main():
        d = tempfile.mkdtemp()
        b = B.__new__(B)
        b.args = types.SimpleNamespace(name="wasian weezing", team_request=1)
        b.proffered = tr.Proffered(os.path.join(d, "p.tsv"), 1)
        b.heard, b.vet_queue, b.vetting, b.vet_timer, b.tasks = {}, [], None, None, set()
        b.emit = lambda *a, **k: None
        sent, fetched = [], []
        b.send = lambda room, text: sent.append((room, text))
        tr_fetch = tr.fetch
        tr.fetch = lambda paste: fetched.append(paste) or (PASTE if paste != "bad" and paste != "bad1" else "Notamon slur\n")

        async def settle():
            while b.tasks:
                await asyncio.gather(*b.tasks)

        room = "battle-gen3ou-1"
        b.hear(room, "|player|p1|Wasian Weezing|1|1500\n|player|p2|Foe Name|2|1400\n|start")
        assert "pokepaste" in sent[-1][1] and sent[-1][1].endswith("my next game.")
        n = len(sent)
        b.hear(room, "|start")
        assert len(sent) == n  # offered once
        # a spectator, a nameless forgery in the text, and a spectator on the |c:| form
        b.hear(room, "|c| Spectator|https://pokepast.es/aaaa")
        b.hear(room, "|c| Spectator||c| Foe Name|https://pokepast.es/aaaa")
        b.hear(room, "|c:|1700000000| Spectator|https://pokepast.es/aaaa")
        await settle()
        assert not fetched, fetched
        # bad pastes: nothing of the paste is said
        b.hear(room, "|c|+Foe Name|pokepast.es/bad")
        await settle()
        assert fetched == ["bad"] and "slur" not in sent[-1][1].lower() and b.proffered.head() is None
        b.hear(room, "|c| Foe Name|pokepast.es/abcd")
        await settle()
        assert sent[-1][1] == f"/vtm {tr_format()}" and sent[-2][1].startswith("/utm Snorlax||")
        b.vetted("Your team was rejected for the following reasons:||||- Mr. Mime can't learn Rest.")
        assert sent[-1] == (room, "That team isn't legal in Gen 3 OU: Mr. Mime can't learn Rest.")
        assert b.vetted("something else") is False
        b.hear(room, "|c| Foe Name|pokepast.es/abcd")
        await settle()
        assert b.vetted("unrelated popup") is False and b.vetting is not None
        assert b.vetted("Your team is valid for [Gen 3] OU.") is True
        assert sent[-1][1].startswith("Got it: Snorlax, Skarmory") and b.proffered.head()["user"] == "foename"
        assert b.next_team() == ("paste abcd", b.proffered.head()["packed"])
        n = len(fetched)
        b.hear(room, "|c| Foe Name|pokepast.es/eeee")
        await settle()
        assert len(fetched) == n  # one team a game
        # the same player next game: taken too, behind the first
        room2 = "battle-gen3ou-2"
        b.hear(room2, "|player|p2|Foe Name|2|\n|start")
        assert "pokepaste" in sent[-1][1]
        b.hear(room2, "|c| Foe Name|pokepast.es/ffff")
        await settle()
        assert b.vetted("Your team is valid for [Gen 3] OU.") is True
        assert sent[-1][1].endswith("I'll play it for 1 game, after the 1 team ahead of it.") and len(b.proffered.teams) == 2
        # three bad links end it; the room's end stops the listening
        room3 = "battle-gen3ou-3"
        b.hear(room3, "|player|p1|Other|2|\n|start")
        for i in range(5):
            b.hear(room3, "|c| Other|pokepast.es/bad1")
            await settle()
        assert fetched.count("bad1") == 3
        b.hear(room3, "|deinit")
        assert room3 not in b.heard
        tr.fetch = tr_fetch

    def tr_format():
        return showdown.FORMAT

    asyncio.run(main())


if __name__ == "__main__":
    links()
    parse()
    queue()
    if "--no-bot" not in sys.argv:
        bot()
    print("ok")

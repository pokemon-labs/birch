"""Teams the foe offers in chat (`--team-request`, the user's ask, 2026-11-05):
the pure parts, with no torch or websocket; python/play/showdown.py's Bot does
the chat, the fetch's scheduling and the server's validation.

Nothing a player wrote reaches the server or the chat. The paste is fetched
from a URL built from a hex id alone, read by hoenn's parser through
birch.parse_teams (the env's parser, which drops nicknames), and packed from
hoenn's display names, so a nickname, a title or a line like "/ban x"
has no way into /utm. hoenn's own errors quote the paste, so they go to the
log and never to the chat.
"""

import os
import re
import urllib.request

import birch

MAX_PASTE = 64 * 1024  # bytes; a team's export is about 1.5 KB
FETCH_TIMEOUT = 10  # seconds

# "pokepast.es/ID", not "notpokepast.es/ID" or "pokepast.es.evil.com/ID"
LINK = re.compile(r"(?<![\w.-])(?:https?://)?(?:www\.)?pokepast\.es/([0-9a-f]{1,32})(?![\w-])", re.I)


class TeamError(Exception):
    """A paste that can't be used. `why` is for the log only: it can quote the paste."""

    def __init__(self, why):
        super().__init__(why)
        self.why = why


def find_link(text):
    """The first pokepaste id in a chat message, or None."""
    m = LINK.search(text)
    return m.group(1).lower() if m else None


def fetch(paste_id):
    """The paste's export text. Blocks: run it off the event loop."""
    assert re.fullmatch(r"[0-9a-f]+", paste_id)
    req = urllib.request.Request(f"https://pokepast.es/{paste_id}/raw", headers={"User-Agent": "birch-bot"})
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as r:
        body = r.read(MAX_PASTE + 1)
    if len(body) > MAX_PASTE:
        raise TeamError("paste too long")
    return body.decode("utf-8", "replace")


def read_team(text, fmt):
    """Export text -> the first team's Sets. Raises TeamError if no team parses."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "")
    # the parser skips text before a header
    teams, errors = birch.parse_teams(f"=== [{fmt}] paste ===\n{text}\n")
    if not teams:
        raise TeamError(f"parse: {errors[0] if errors else 'no team'}")
    return teams[0].sets


def pack_name(s):
    return re.sub(r"[^A-Za-z0-9]", "", s)


def spread(stats, blank):
    """A Stats in Showdown's packed order (HP, Atk, Def, SpA, SpD, Spe), `blank` values left out."""
    v = [stats.hp, stats.atk, stats.def_, stats.spa, stats.spd, stats.spe]
    return "" if all(x == blank for x in v) else ",".join("" if x == blank else str(x) for x in v)


def move_text(s, m):
    """A move's packed name; Hidden Power with its type, from the IVs."""
    name = pack_name(birch.move_name(m))
    if m == birch.move_id("Hidden Power"):
        name += birch.type_name(birch.move_table.type[birch.hidden_power(s.ivs).move])
    return name


def pack(sets):
    """Sets -> Showdown's packed team, with no nicknames; gender is left to the server."""
    out = []
    for s in sets:
        moves = [move_text(s, m) for m in s.moves if m]
        level = "" if s.level == 100 else s.level
        happiness = "" if s.happiness == 255 else s.happiness
        # name|species|item|ability|moves|nature|evs|gender|ivs|shiny|level|happiness
        out.append(f"{pack_name(birch.species_name(s.species))}||{pack_name(birch.item_name(s.item))}"
                   f"|{pack_name(birch.ability_name(s.ability))}|{','.join(moves)}"
                   f"|{birch.nature_name(s.nature)}|{spread(s.evs, 0)}||{spread(s.ivs, 31)}||{level}|{happiness}")
    return "]".join(out)


class Proffered:
    """The waiting teams, oldest first; each plays its next `repeat` games
    before the pool does. The file (GAMES_DIR/proffered.tsv: name, games left,
    player, packed team) keeps them over a restart."""

    def __init__(self, path, repeat):
        self.path, self.repeat = path, repeat
        self.teams = []
        if os.path.exists(path):
            for line in open(path):
                name, left, user, packed = line.rstrip("\n").split("\t")
                self.teams.append({"name": name, "left": int(left), "user": user, "packed": packed})

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            for t in self.teams:
                f.write(f"{t['name']}\t{t['left']}\t{t['user']}\t{t['packed']}\n")
        os.replace(tmp, self.path)

    def head(self):
        return self.teams[0] if self.teams else None

    def add(self, user, paste_id, packed):
        """Returns how many teams wait ahead of it."""
        ahead = len(self.teams)
        self.teams.append({"name": f"paste {paste_id}", "left": self.repeat, "user": user, "packed": packed})
        self.save()
        return ahead

    def played(self, name):
        """A battle started with the team called `name`; a pool team's name is no match."""
        for t in self.teams:
            if t["name"] == name:
                t["left"] -= 1
                if t["left"] <= 0:
                    self.teams.remove(t)
                self.save()
                return

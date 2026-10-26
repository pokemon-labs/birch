"""Plays Showdown with a checkpoint's policy (draft, 2026-10-26, the user's
ask): logs in, accepts every gen3ou challenge (or one user's, with
`--accept-from`) with a team drawn at random from a pool, rejects other
formats, and plays each battle; several at once. It doesn't challenge: the
server refuses challenges from a new account on a datacenter address.

    python nn/showdown.py --ckpt runs/p2_D/ckpt1700.pt --teams pool.tsv \
        --login login.txt [--games-dir games]

`--teams` has a line per team, its name, a tab, and the packed team.
`--login` is a file of two lines, the name and the password. The policy is
the checkpoint's EMA weights (`--weights`), sampled from its softmax at
temperature 1 (the actor's greedy=False), on the CPU, with the history
window D trains with (`--window`).

The battle room's text and requests go through src/client.hpp
(birch_client), which gives the tokens, request fields and choices training
gives. A request with one choice is answered without the net and its tokens
join the next decision, as in training. Showdown sends a log chunk and then
the requests (sim/battle.ts sendUpdates), but the live server is unchecked,
so a request is answered SETTLE seconds after it arrives, every room message
fed by then. If the client can't read the battle, the rest of it is played
with "/choose default".

Each battle's raw room text goes to GAMES_DIR/ROOM.log and its decisions
(choices, probabilities, value) to GAMES_DIR/ROOM.jsonl, to replay failures
through tools/check_client."""

import argparse
import asyncio
import json
import os
import sys
import time
import traceback
import urllib.parse
import urllib.request

import numpy as np
import torch
import websockets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import birch_client  # noqa: E402
from actor import Actor  # noqa: E402
from agents import load_policy  # noqa: E402

SERVER = "wss://sim3.psim.us/showdown/websocket"
LOGIN = "https://play.pokemonshowdown.com/api/login"
FORMAT = "gen3ou"
SETTLE = 0.5  # seconds a request waits for more of the room's messages
RECONNECT = 30  # seconds before reconnecting


def to_id(s):
    return "".join(c for c in s.lower() if c.isalnum())


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def login(name, password, challstr):
    data = urllib.parse.urlencode({"name": name, "pass": password, "challstr": challstr}).encode()
    # Cloudflare refuses urllib's default User-Agent (error 1010)
    request = urllib.request.Request(LOGIN, data=data, headers={"User-Agent": "birch-bot/0.1"})
    with urllib.request.urlopen(request, timeout=30) as r:
        text = r.read().decode()
    j = json.loads(text[1:] if text.startswith("]") else text)
    assertion = j.get("assertion") or ""
    if not assertion or assertion.startswith(";;"):
        raise RuntimeError(f"login failed: {text[:300]}")
    return assertion


class Battle:
    def __init__(self, bot, room):
        self.bot, self.room = bot, room
        self.client = birch_client.Client()
        self.actor = Actor(bot.policy, 1, "cpu", amp=False, window=bot.args.window)
        self.game = bot.games
        self.request = None  # the latest request's JSON, not yet answered
        self.timer = None
        self.broken = False
        self.decisions = 0
        self.raw = open(os.path.join(bot.args.games_dir, room + ".log"), "a")
        self.out = open(os.path.join(bot.args.games_dir, room + ".jsonl"), "a")

    def fail(self, where, e):
        if not self.broken:
            say(self.room, f"client failed in {where}, playing on with /choose default:", repr(e))
            self.out.write(json.dumps({"error": where, "what": repr(e), "trace": traceback.format_exc()}) + "\n")
            self.out.flush()
        self.broken = True

    def message(self, text):
        self.raw.write(text + "\n\x00\n")  # messages separated by a NUL line
        self.raw.flush()
        lines = text.split("\n")
        for line in lines:
            if line.startswith("|request|"):
                self.request = line[len("|request|"):]
            elif line.startswith("|error|"):
                say(self.room, line)
        if not self.broken:
            try:
                self.client.feed(text)
                unknown = self.client.unknown()
                if unknown:
                    say(self.room, "unknown tags:", unknown)
            except Exception as e:  # noqa: BLE001
                self.fail("feed", e)
        if self.request is not None:
            if self.timer:
                self.timer.cancel()
            self.timer = asyncio.get_running_loop().call_later(SETTLE, self.decide)
        for line in lines:
            if line.startswith("|win|") or line == "|tie" or line.startswith("|tie|"):
                won = line.startswith("|win|") and to_id(line[5:]) == to_id(self.bot.args.name)
                result = "win" if won else "tie" if line.startswith("|tie") else "loss"
                say(self.room, "ended:", result, f"after {self.decisions} decisions")
                self.out.write(json.dumps({"result": result}) + "\n")
                self.out.flush()
                self.bot.ended(self.room)

    def decide(self):
        self.timer = None
        text, self.request = self.request, None
        if text is None:
            return
        rqid = None
        try:
            rqid = json.loads(text).get("rqid") if text != "null" else None
        except ValueError:
            pass
        if not self.broken:
            try:
                if not self.client.request(text):
                    return  # a wait
                if self.client.n == 1:  # answered without the net, as in training
                    self.bot.send(self.room, self.client.choice(0))
                    return
                d = self.client.take()
                obs = dict(d, battle=np.zeros(1, np.uint32), game=np.array([self.game], np.uint32),
                           player=np.zeros(1, np.uint8))
                with torch.no_grad():
                    picks, logp, value = self.actor.act(obs)
                i = int(picks[0])
                n = self.client.n
                probs = logp[0, :n].exp().tolist()
                cmd = self.client.choice(i)
                self.decisions += 1
                self.out.write(json.dumps({"rqid": rqid, "pick": i, "cmd": cmd,
                                           "choices": [self.client.choice(k).split("|")[0][8:] for k in range(n)],
                                           "probs": [round(p, 4) for p in probs],
                                           "p_win": round(float(torch.sigmoid(value[0])), 4),
                                           "tokens": int(d["offsets"][1])}) + "\n")
                self.out.flush()
                self.bot.send(self.room, cmd)
                return
            except Exception as e:  # noqa: BLE001
                self.fail("request", e)
        try:
            req = json.loads(text)
        except ValueError:
            return
        if req.get("wait"):
            return
        self.bot.send(self.room, f"/choose default|{rqid}" if rqid is not None else "/choose default")


class Bot:
    def __init__(self, args):
        self.args = args
        torch.set_num_threads(args.threads)
        self.policy = load_policy(args.ckpt, "cpu", args.weights)
        self.pool = [line.rstrip("\n").split("\t") for line in open(args.teams) if "\t" in line]
        self.rng = np.random.default_rng()
        self.battles = {}
        self.team_for = {}  # challenger's ID -> the team name we accepted with
        self.games = 0
        self.ws = None

    def send(self, room, text):
        shown = "/trn ..." if text.startswith("/trn") else text[:120]
        say(room or "global", ">", shown)
        asyncio.get_running_loop().create_task(self.ws.send(f"{room}|{text}"))

    def accept(self, user):
        # a fresh account on a datacenter address may not challenge, but may
        # accept; /utm sets the team for the next battle
        name, packed = self.pool[self.rng.integers(len(self.pool))]
        self.team_for[to_id(user)] = name
        say("accepting", user, "with", name)
        self.send("", f"/utm {packed}")
        self.send("", f"/accept {user}")

    def challenged(self, user, fmt):
        if self.args.accept_from and to_id(user) != to_id(self.args.accept_from):
            return
        if to_id(fmt) == FORMAT:
            self.accept(user)
        else:
            self.send("", f"/reject {user}")

    def ended(self, room):
        self.battles.pop(room, None)
        self.games += 1
        self.send("", f"/leave {room}")

    def global_message(self, line):
        p = line.split("|")
        tag = p[1] if len(p) > 1 else ""
        if tag == "challstr":
            challstr = "|".join(p[2:])
            assertion = login(self.args.name, self.args.password, challstr)
            self.send("", f"/trn {self.args.name},0,{assertion}")
        elif tag == "updateuser":
            say("logged in as", repr(p[2]), "named" if p[3] == "1" else "guest")
        elif tag == "updatechallenges":
            for user, fmt in (json.loads(p[2]).get("challengesFrom") or {}).items():
                self.challenged(user, fmt)
        elif tag == "popup":
            say("popup:", "|".join(p[2:])[:300])
        elif tag == "pm":
            say("pm:", "|".join(p[2:])[:300])
            # a challenge: "|pm| SENDER|RECEIVER|/challenge FORMAT|..."
            if len(p) > 4 and p[4].startswith("/challenge ") and to_id(p[2]) != to_id(self.args.name):
                self.challenged(p[2].strip(), p[4][len("/challenge "):])

    def room_message(self, room, body):
        if room not in self.battles:
            if "|init|battle" not in body:
                return  # a battle we left
            title = next((l[len("|title|"):] for l in body.split("\n") if l.startswith("|title|")), "")
            foes = [u for u in (to_id(x) for x in title.split(" vs. ")) if u != to_id(self.args.name)]
            team = self.team_for.pop(foes[0], "?") if foes else "?"
            say("battle", room, title, "| team:", team)
            self.battles[room] = Battle(self, room)
            self.battles[room].out.write(json.dumps({"title": title, "team": team, "ckpt": self.args.ckpt}) + "\n")
        self.battles[room].message(body)

    async def run(self):
        async with websockets.connect(SERVER, max_size=None) as ws:
            self.ws = ws
            async for text in ws:
                try:
                    if text.startswith(">"):
                        room, _, body = text[1:].partition("\n")
                        if room.startswith("battle-"):
                            self.room_message(room, body)
                        continue
                    for line in text.split("\n"):
                        if line.startswith("|"):
                            self.global_message(line)
                except Exception:  # noqa: BLE001
                    say("error handling a message:", traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", default="ema", choices=["ema", "net"])
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--teams", required=True, help="the team pool: lines of NAME, a tab, a packed team")
    ap.add_argument("--accept-from", default="", help="accept only this user's challenges (none: anyone's)")
    ap.add_argument("--login", required=True, help="a file: the name, then the password")
    ap.add_argument("--games-dir", default="games")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    args.name, args.password = open(args.login).read().split("\n")[:2]
    os.makedirs(args.games_dir, exist_ok=True)
    bot = Bot(args)
    say(f"policy {args.ckpt} ({args.weights}), window {args.window}; {len(bot.pool)} teams; "
        f"accepting {FORMAT} challenges from {args.accept_from or 'anyone'}")
    while True:  # reconnect; battles in progress are lost to the server's timer
        try:
            asyncio.run(bot.run())
            say("disconnected")
        except Exception:  # noqa: BLE001
            say("connection failed:", traceback.format_exc())
        bot.battles.clear()
        time.sleep(RECONNECT)


if __name__ == "__main__":
    main()

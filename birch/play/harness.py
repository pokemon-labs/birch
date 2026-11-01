"""The agent harness (2026-10-31, the user's ask): a Claude Code agent per
battle, on top of birch/play/showdown.py's control port. The agent plays the
policy's pick each decision and may say a few words in the room. Its rules
are in birch/play/harness_prompt.md.

    python -m birch.play.harness run --port 8767 --games-dir ~/glegle/games [--dir ~/glegle/harness]

`run` connects to the bot's control port, sets new battles (and running
ones) to `propose`, and sets them back to `auto` when it stops; the bot's
`--deadline` plays the pick for a decision the agent doesn't answer. Run the
bot with `--leave-after 30` or so, so the agent can say gg before the room
is left (the glegle settings leave after 5 s). For each battle `run` makes
DIR/ROOM/ with
- meta.json: the room, the foe's ID, the title, the games dir and the port;
- context.md: harness_prompt.md filled in, the agent's whole prompt;
- events.jsonl: the room's control-port events;
- decision.json: the pending decision (removed when committed or
  superseded), end.json once the game ends;
- agent.jsonl, agent.err: the agent's stream-json output and its stderr;
and starts `claude -p` there with context.md on stdin, allowed only this
module's commands. Its working directory is DIR/ROOM, outside the repo, so
the repo's CLAUDE.md and memory don't load. An agent still running
END_GRACE seconds after its game ended is stopped. One that exits before
the end isn't restarted.

The agent's commands, run in DIR/ROOM (their state is seen.json there):
- `next`: waits (at most WAIT seconds) for a decision it hasn't seen, the
  end, or someone else's chat line, then prints the log since the last look
  as plain text (from the bot's GAMES_DIR/ROOM.log) and the pending decision:
  the choices with the net's probabilities, the pick (sampled by the bot,
  after its --temperature and --min-prob), P(win), the seconds left and our
  team.
- `play`: commits the pending decision's pick (control `auto` with its
  rqid), then does `next`.
- `say TEXT`: says TEXT in the room, lowercased, at most SAY_LEN
  characters, at least SAY_GAP seconds after the last and at most SAY_MAX
  a game; sent with control `raw`, since the bot drops the battle (and
  `say` refuses the room) as soon as it ends.
- `log`: the whole log so far.
The bookkeeping state isn't shown yet."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time

WAIT = 90  # seconds `next` waits (under the agent's Bash timeout) before printing "nothing yet"
POLL = 0.3  # seconds between `next`'s looks at the files
SAY_LEN = 100
SAY_GAP = 10  # seconds between chat lines
SAY_MAX = 10  # chat lines a game
END_GRACE = 90  # seconds after the end before a still-running agent is stopped
RETRY = 5  # seconds before reconnecting to the bot
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROMPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_prompt.md")
DISALLOWED = "Write Edit NotebookEdit WebFetch WebSearch Agent"


def to_id(s):
    return "".join(c for c in s.lower() if c.isalnum())


def command(port, c):
    """One control command; returns the reply."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall((json.dumps(c) + "\n").encode())
        return json.loads(s.makefile("r", encoding="utf-8").readline() or '{"ok": false, "error": "no reply"}')


def load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


# ---- the log as plain text

STATUS = dict(slp="asleep", par="paralyzed", brn="burned", psn="poisoned", tox="badly poisoned", frz="frozen")
SKIP = {"", "request", "j", "J", "l", "L", "n", "N", "t:", "gametype", "gen", "tier", "rule", "rated", "upkeep",
        "init", "title", "teamsize", "clearpoke", "poke", "teampreview", "start", "seed", "split", "-hint",
        "debug", "html", "uhtml", "uhtmlchange", "badge", "sentchoice", "timestamp", "-anim"}


def battle_lines(games_dir, room):
    """The room's log lines so far, requests left out."""
    try:
        with open(os.path.join(games_dir, room + ".log"), encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return []
    return [l for l in text.split("\n") if l and l != "\x00" and not l.startswith("|request|")]


class Renderer:
    """Turns Showdown protocol lines into plain text from our side's view:
    'your Skarmory', "opp's Tyranitar". `me` is our side ("p1"/"p2"), or
    found from the |player| lines and the foe's ID."""

    def __init__(self, me=None, foe=None):
        self.me, self.foe, self.names = me, foe, {}

    def side(self, s):
        s = s[:2]
        if self.me is None:
            return s
        return "you" if s == self.me else "opp"

    def who(self, ident):
        pos, _, name = ident.partition(": ")
        if len(pos) == 2 or not name:  # a side, "p1: name"
            return f"{pos[:2]}'s side" if self.me is None else ("your side" if pos[:2] == self.me else "opp's side")
        if self.me is None:
            return f"{pos[:2]}'s {name}"
        return ("your " if pos[:2] == self.me else "opp's ") + name

    def speaker(self, user):
        u = to_id(user.lstrip(" +%@*#&~"))
        for s, n in self.names.items():
            if to_id(n) == u:
                return f"{n} ({self.side(s)})" if self.me else n
        return f"{user.strip()} (spectator)"

    @staticmethod
    def notes(parts):
        """' (Leftovers)' for "[from] item: Leftovers"; "[of] ..." and
        "[silent]" left out."""
        out = []
        for p in parts:
            if p.startswith("[from]"):
                out.append(p[6:].strip().split(": ")[-1])
            elif not p.startswith("[of]") and p not in ("[silent]", "[still]", "[upkeep]"):
                out.append(p.strip("[]"))
        return f" ({', '.join(out)})" if out else ""

    @staticmethod
    def hp(s):
        s = s.replace(" fnt", "")
        if " " in s:
            s, st = s.split(" ", 1)
            return f"{s} {STATUS.get(st, st)}"
        return s

    def line(self, raw):
        """The text for one line, None to leave it out."""
        p = raw.split("|")
        tag = p[1] if len(p) > 1 else ""
        a = p[2:]
        plain = [x for x in a if not x.startswith("[")]
        tags = [x for x in a if x.startswith("[")]
        if tag in SKIP:
            return None
        if tag == "player" and len(a) >= 2 and a[1]:
            self.names[a[0]] = a[1]
            if self.me is None and self.foe:
                if to_id(a[1]) == self.foe:
                    self.me = "p2" if a[0] == "p1" else "p1"
            return f"{a[1]} is {a[0]}" + (f" ({self.side(a[0])})" if self.me else "")
        if tag == "turn":
            return f"\n== turn {a[0]} =="
        if tag in ("c", "c:"):
            user, text = (a[1], "|".join(a[2:])) if tag == "c:" else (a[0], "|".join(a[1:]))
            return f"[chat] {self.speaker(user)}: {text}"
        if tag in ("win", "tie"):
            return f"== game over: {a[0]} won ==" if tag == "win" else "== game over: a tie =="
        if tag == "inactive" or tag == "inactiveoff":
            text = "|".join(a)
            return None if text.startswith("Time left") or "seconds left" in text else f"timer: {text}"
        if tag in ("raw", "-message", "message", "error"):
            return "|".join(a)
        if not plain:
            return tag.lstrip("-")
        w = self.who(plain[0]) if ":" in plain[0] or plain[0][:2] in ("p1", "p2") else plain[0]
        n = self.notes(tags)
        if tag in ("switch", "drag", "replace"):
            name = plain[0].partition(": ")[2]
            side = self.side(plain[0])
            hp = self.hp(plain[2]) if len(plain) > 2 else ""
            verb = "dragged in" if tag == "drag" else "sent out"
            return f"{side} {verb} {name} ({hp})" if self.me else f"{plain[0][:2]} {verb} {name} ({hp})"
        if tag == "move":
            tgt = ""
            if len(plain) > 2 and plain[2] and plain[2] != plain[0]:
                tgt = f" on {self.who(plain[2])}"
            return f"{w} used {plain[1]}{tgt}{n}"
        if tag in ("-damage", "-heal", "-sethp"):
            return f"{w}: {self.hp(plain[1])}{n}" if len(plain) > 1 else f"{w}{n}"
        if tag == "faint":
            return f"{w} fainted"
        if tag == "-status":
            return f"{w} is {STATUS.get(plain[1], plain[1])}{n}"
        if tag == "-curestatus":
            return f"{w} is cured of {STATUS.get(plain[1], plain[1])}{n}"
        if tag in ("-boost", "-unboost"):
            sign = "+" if tag == "-boost" else "-"
            return f"{w}: {plain[1]} {sign}{plain[2] if len(plain) > 2 else ''}{n}"
        if tag == "-weather":
            if "[upkeep]" in tags:
                return None
            return "the weather cleared" if plain[0] == "none" else f"weather: {plain[0]}{n}"
        if tag == "-supereffective":
            return "  super effective"
        if tag == "-resisted":
            return "  not very effective"
        if tag == "-crit":
            return "  a critical hit"
        if tag == "-miss":
            return f"{w} missed"
        if tag == "-immune":
            return f"{w} is immune{n}"
        if tag == "-fail":
            return f"  but it failed{n}"
        if tag == "cant":
            return f"{w} can't move ({plain[1] if len(plain) > 1 else '?'}){n}"
        if tag in ("-sidestart", "-sideend", "-start", "-end"):
            what = plain[1].split(": ")[-1] if len(plain) > 1 else "?"
            return f"{w}: {what} {'started' if tag.endswith('start') else 'ended'}{n}"
        if tag in ("-item", "-enditem", "-ability", "-activate", "-fieldstart", "-fieldend"):
            what = plain[1].split(": ")[-1] if len(plain) > 1 else ""
            label = {"-item": "item", "-enditem": "lost item", "-ability": "ability"}.get(tag, tag.lstrip("-"))
            return f"{w}: {label} {what}{n}".rstrip()
        rest = " ".join(self.who(x) if x[:2] in ("p1", "p2") and ": " in x else x for x in plain[1:])
        return f"{w}: {tag.lstrip('-')} {rest}{n}".rstrip()

    def render(self, lines):
        out = []
        for l in lines:
            try:
                t = self.line(l)
            except (IndexError, ValueError):
                t = l
            if t is not None:
                out.append(t)
        return out


def team_line(req):
    """'your team: Tyranitar 341/341 (active), Skarmory 210/334 burned, ...'
    from the request."""
    try:
        mons = req["side"]["pokemon"]
    except (KeyError, TypeError):
        return None
    parts = []
    for m in mons:
        name = m.get("details", "?").split(",")[0]
        cond = m.get("condition", "")
        cond = "fainted" if cond.endswith("fnt") else Renderer.hp(cond)
        parts.append(f"{name} {cond}" + (" (active)" if m.get("active") else ""))
    return "your team: " + ", ".join(parts)


def decision_text(d, now=None):
    """The pending decision: its choices by the net's probability, the pick
    marked, P(win), seconds left and our team."""
    now = time.time() if now is None else now
    head = f"decision (turn {d.get('turn')}"
    if d.get("deadline") is not None:
        left = d["deadline"] - (now - d.get("time", now))
        head += f", {max(0, left):.0f} s left"
    if d.get("p_win") is not None:
        head += f", P(win) {d['p_win']:.0%}"
    out = [head + "):"]
    if d.get("broken") or not d.get("probs"):
        out.append("  the client can't read this battle; play sends /choose default")
    else:
        order = sorted(range(len(d["choices"])), key=lambda k: -d["probs"][k])
        for k in order:
            out.append(f"  {d['probs'][k]:4.0%}  {d['choices'][k]}" + ("  <- pick" if k == d.get("pick") else ""))
    t = team_line(d.get("request"))
    if t:
        out.append(t)
    return out


# ---- the agent's commands (in DIR/ROOM)

class Room:
    def __init__(self, path="."):
        self.path = path
        self.meta = load(os.path.join(path, "meta.json"))
        if self.meta is None:
            sys.exit("no meta.json here: run in a battle's harness directory")
        self.seen = load(os.path.join(path, "seen.json"), dict(lines=0, rqid=None, played=None, end=False, says=[]))

    def file(self, name):
        return os.path.join(self.path, name)

    def decision(self):
        d = load(self.file("decision.json"))
        return d if d and d.get("rqid") != self.seen["played"] else None

    def renderer(self):
        d = load(self.file("decision.json")) or {}
        side = (d.get("request") or {}).get("side", {}).get("id") or self.meta.get("side")
        return Renderer(side, self.meta.get("foe"))

    def lines(self):
        return battle_lines(self.meta["games_dir"], self.meta["room"])

    def news(self, lines):
        """Whether there's something for the agent: a decision it hasn't
        seen, the end, or another player's chat line."""
        d = self.decision()
        if d and d.get("rqid") != self.seen["rqid"]:
            return True
        if os.path.exists(self.file("end.json")) and not self.seen["end"]:
            return True
        r = self.renderer()
        r.render(lines[:self.seen["lines"]])  # learns the names
        mine = to_id(r.names.get(r.me, "")) if r.me else None
        for l in lines[self.seen["lines"]:]:
            p = l.split("|")
            if len(p) > 3 and p[1] in ("c", "c:"):
                user = p[3] if p[1] == "c:" else p[2]
                if to_id(user.lstrip(" +%@*#&~")) != mine:
                    return True
        return False

    def next(self, wait=None):
        stop = time.time() + (WAIT if wait is None else wait)
        lines = self.lines()
        while not self.news(lines) and time.time() < stop:
            time.sleep(POLL)
            lines = self.lines()
        r = self.renderer()
        r.render(lines[:self.seen["lines"]])
        out = r.render(lines[self.seen["lines"]:])
        self.seen["lines"] = len(lines)
        end = load(self.file("end.json"))
        d = self.decision()
        if end:
            self.seen["end"] = True
            out.append(f"== the game is over: {end.get('result')} ==")
            out.append("say gg now if it's earned (see your rules), then stop.")
        elif d:
            self.seen["rqid"] = d.get("rqid")
            out += decision_text(d)
        elif not out:
            out.append("nothing yet")
        save(self.file("seen.json"), self.seen)
        print("\n".join(out))

    def play(self):
        d = self.decision()
        if d is None:
            print("no decision waiting")
        else:
            reply = command(self.meta["port"], dict(cmd="auto", room=self.meta["room"], rqid=d.get("rqid")))
            self.seen["played"] = self.seen["rqid"] = d.get("rqid")
            save(self.file("seen.json"), self.seen)
            if reply.get("ok"):
                pick = reply.get("pick")
                what = d["choices"][pick] if pick is not None and d.get("choices") else "the default"
                print(f"played {what}")
            else:
                print(f"not played: {reply.get('error')} (the deadline may have played the pick already)")
        self.next()

    def say(self, text):
        text = " ".join(text.split()).lower()[:SAY_LEN]
        now = time.time()
        says = self.seen["says"]
        if not text or text[0] in "/!":
            sys.exit("not said: empty, or starts with / or !")
        if len(says) >= SAY_MAX:
            sys.exit(f"not said: {SAY_MAX} lines this game already")
        if says and now - says[-1] < SAY_GAP:
            sys.exit(f"not said: the last line was {now - says[-1]:.0f} s ago (at least {SAY_GAP} s apart)")
        reply = command(self.meta["port"], dict(cmd="raw", room=self.meta["room"], text=text))
        if not reply.get("ok"):
            sys.exit(f"not said: {reply.get('error')}")
        says.append(now)
        save(self.file("seen.json"), self.seen)
        print(f"said: {text}")

    def log(self):
        print("\n".join(self.renderer().render(self.lines())))


# ---- run: the bot's events, an agent per battle

class Harness:
    def __init__(self, args):
        self.args = args
        self.agents = {}  # room -> Popen
        self.ended = {}  # room -> when its end event came
        os.makedirs(args.dir, exist_ok=True)

    def say(self, *a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)

    def room_dir(self, room):
        return os.path.join(self.args.dir, room)

    def start(self, room, foe, title):
        if room in self.agents:
            return
        d = self.room_dir(room)
        os.makedirs(d, exist_ok=True)
        meta = load(os.path.join(d, "meta.json")) or {}
        meta.update(room=room, title=title or meta.get("title"), foe=foe or meta.get("foe"),
                    games_dir=os.path.abspath(os.path.expanduser(self.args.games_dir)), port=self.args.port)
        save(os.path.join(d, "meta.json"), meta)
        cmd = f"{sys.executable} -m birch.play.harness"
        with open(PROMPT) as f:
            context = f.read().format(room=room, foe=meta["foe"] or "someone", cmd=cmd)
        with open(os.path.join(d, "context.md"), "w") as f:
            f.write(context)
        argv = [self.args.claude, "-p", "--model", self.args.model, "--output-format", "stream-json", "--verbose",
                "--no-session-persistence", "--allowedTools", f"Bash({cmd} *)", "--disallowedTools", DISALLOWED]
        if self.args.effort:
            argv += ["--effort", self.args.effort]
        if self.args.max_budget_usd:
            argv += ["--max-budget-usd", str(self.args.max_budget_usd)]
        env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
        self.agents[room] = subprocess.Popen(
            argv, cwd=d, env=env, stdin=open(os.path.join(d, "context.md")),
            stdout=open(os.path.join(d, "agent.jsonl"), "a"), stderr=open(os.path.join(d, "agent.err"), "a"))
        self.say(room, "agent started, pid", self.agents[room].pid, "| foe:", meta["foe"])

    def handle(self, e):
        room = e.get("room")
        if not room:
            return
        d = self.room_dir(room)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "events.jsonl"), "a") as f:
            f.write(json.dumps(e) + "\n")
        kind = e.get("event")
        if kind == "battle":
            self.start(room, e.get("foe"), e.get("title"))
        elif kind == "decision":
            if room not in self.agents and room not in self.ended:
                self.start(room, None, None)  # a battle from before we connected
            e.setdefault("time", time.time())
            meta = load(os.path.join(d, "meta.json")) or {}
            side = (e.get("request") or {}).get("side", {}).get("id")
            if side and meta.get("side") != side:
                save(os.path.join(d, "meta.json"), dict(meta, side=side))
            save(os.path.join(d, "decision.json"), e)
        elif kind in ("committed", "superseded"):
            cur = load(os.path.join(d, "decision.json"))
            if cur is not None and cur.get("rqid") == e.get("rqid"):
                os.remove(os.path.join(d, "decision.json"))
            if kind == "committed" and e.get("source") == "deadline":
                self.say(room, "the deadline played rqid", e.get("rqid"))
        elif kind == "end":
            if os.path.exists(os.path.join(d, "decision.json")):
                os.remove(os.path.join(d, "decision.json"))
            save(os.path.join(d, "end.json"), e)
            self.ended[room] = time.time()
            self.say(room, "ended:", e.get("result"))

    def reap(self):
        for room, p in list(self.agents.items()):
            if p.poll() is not None:
                self.say(room, "agent exited", p.returncode, "" if room in self.ended else "before the end")
                del self.agents[room]
            elif room in self.ended and time.time() - self.ended[room] > END_GRACE:
                self.say(room, f"agent still running {END_GRACE} s after the end: stopped")
                p.terminate()
        for room, t in list(self.ended.items()):
            if time.time() - t > 3600:
                del self.ended[room]

    def set_modes(self, mode):
        command(self.args.port, dict(cmd="mode", mode=mode))
        state = command(self.args.port, dict(cmd="state"))
        for room in state.get("battles", {}):
            command(self.args.port, dict(cmd="mode", room=room, mode=mode))
        return state

    def session(self):
        state = self.set_modes(self.args.mode)
        for room, b in state.get("battles", {}).items():
            if room not in self.agents:
                self.start(room, None, b.get("title"))
        s = socket.create_connection(("127.0.0.1", self.args.port))
        s.settimeout(1.0)
        s.sendall(b'{"cmd": "events"}\n')
        buf = b""
        try:
            while True:
                try:
                    chunk = s.recv(1 << 16)
                    if not chunk:
                        return
                    buf += chunk
                except socket.timeout:
                    pass
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    try:
                        self.handle(json.loads(line))
                    except ValueError:
                        pass
                self.reap()
        finally:
            s.close()

    def run(self):
        self.say(f"harness on port {self.args.port}, dirs in {self.args.dir}, model {self.args.model}")
        signal.signal(signal.SIGTERM, signal.default_int_handler)  # a kill sets the battles back to auto too
        try:
            while True:
                try:
                    self.session()
                    self.say("the bot closed the connection")
                except OSError as e:
                    self.say("can't reach the bot:", e)
                self.reap()
                time.sleep(RETRY)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                self.set_modes("auto")
                self.say("battles set back to auto")
            except OSError:
                pass
            for p in self.agents.values():
                p.terminate()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--port", type=int, default=int(os.environ.get("BIRCH_BOT_PORT", 8765)))
    r.add_argument("--games-dir", required=True, help="the bot's --games-dir")
    r.add_argument("--dir", default=os.path.expanduser("~/glegle/harness"))
    r.add_argument("--mode", default="propose", choices=["propose", "manual"])
    r.add_argument("--claude", default="claude")
    r.add_argument("--model", default="claude-sonnet-5-5")
    r.add_argument("--effort", default="low", help="the agent's effort level (empty: claude's default)")
    r.add_argument("--max-budget-usd", type=float, default=0.0, help="per agent (0: no limit)")
    n = sub.add_parser("next")
    n.add_argument("--wait", type=float)
    sub.add_parser("play")
    s = sub.add_parser("say")
    s.add_argument("text", nargs="+")
    sub.add_parser("log")
    args = ap.parse_args()
    if args.cmd == "run":
        return Harness(args).run()
    room = Room()
    if args.cmd == "next":
        room.next(args.wait)
    elif args.cmd == "play":
        room.play()
    elif args.cmd == "say":
        room.say(" ".join(args.text))
    else:
        room.log()


if __name__ == "__main__":
    main()

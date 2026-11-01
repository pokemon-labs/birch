"""Checks birch/play/harness.py against a fake control port and a fake
`claude` (no bot, no agent, no torch):

    python3 tests/py/test_harness.py

- the log renders as plain text from our side's view, chat attributed;
- `run` makes the battle's directory (meta.json, context.md filled in),
  starts the agent there with context.md on stdin, allowed only the
  harness's commands, sets the bot to propose and back to auto, and keeps
  decision.json and end.json in step with the events;
- `next` prints the new log and the decision (the pick marked), `play`
  commits it with its rqid, `say` lowercases and sends with raw and keeps
  its rate limit, and `next` reports the end.
"""

import contextlib
import io
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from birch.play import harness  # noqa: E402

ROOM = "battle-gen3ou-1"
LOG = [
    "|init|battle", "|title|glegle merchant vs. Foe Guy", "|j|☆glegle merchant", "|j|☆Foe Guy",
    "|player|p1|Foe Guy|1|", "|player|p2|glegle merchant|2|", "|gen|3", "|tier|[Gen 3] OU",
    "|start", "|switch|p1a: Skarmory|Skarmory, M|100/100", "|switch|p2a: Tyranitar|Tyranitar, F|341/341",
    "|-weather|Sandstorm|[from] ability: Sand Stream|[of] p2a: Tyranitar", "|turn|1",
    "|c|☆Foe Guy|hi gl",
]
LOG2 = [
    "|move|p1a: Skarmory|Spikes|p2a: Tyranitar", "|-sidestart|p2: glegle merchant|Spikes",
    "|move|p2a: Tyranitar|Rock Slide|p1a: Skarmory", "|-resisted|p1a: Skarmory", "|-damage|p1a: Skarmory|88/100",
    "|-weather|Sandstorm|[upkeep]", "|-damage|p1a: Skarmory|82/100|[from] Sandstorm",
    "|-damage|p2a: Tyranitar|300/341 brn|[from] brn", "|turn|2",
]
REQUEST = {"rqid": 7, "side": {"name": "glegle merchant", "id": "p2", "pokemon": [
    {"ident": "p2a: Tyranitar", "details": "Tyranitar, F", "condition": "341/341", "active": True},
    {"ident": "p2: Blissey", "details": "Blissey, F", "condition": "0 fnt", "active": False}]}}


def write_log(games, lines):
    with open(os.path.join(games, ROOM + ".log"), "a") as f:
        f.write("\n".join(lines) + "\n\x00\n")


class FakeBot:
    """The control port: records commands, streams the events it's given."""

    def __init__(self):
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen()
        self.port = self.srv.getsockname()[1]
        self.commands, self.listener, self.mode = [], None, "auto"
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            c, _ = self.srv.accept()
            threading.Thread(target=self.client, args=(c,), daemon=True).start()

    def client(self, c):
        f = c.makefile("r")
        for line in f:
            cmd = json.loads(line)
            if cmd["cmd"] == "events":
                self.listener = c
                continue
            self.commands.append(cmd)
            reply = {"ok": True}
            if cmd["cmd"] == "mode" and "room" not in cmd:
                self.mode = cmd["mode"]
            if cmd["cmd"] == "state":
                reply["battles"] = {}
            if cmd["cmd"] == "auto":
                reply["pick"] = 1
            c.sendall((json.dumps(reply) + "\n").encode())

    def emit(self, **e):
        while self.listener is None:
            time.sleep(0.01)
        self.listener.sendall((json.dumps(dict(time=time.time(), **e)) + "\n").encode())

    def close_events(self):
        self.listener.shutdown(socket.SHUT_RDWR)
        self.listener.close()


def until(cond, what, timeout=5):
    stop = time.time() + timeout
    while not cond():
        assert time.time() < stop, what
        time.sleep(0.02)


def output(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*a)
    return buf.getvalue()


def test_render():
    r = harness.Renderer(foe="foeguy")
    text = "\n".join(r.render(LOG + LOG2))
    assert r.me == "p2", r.me
    for want in ["opp sent out Skarmory (100/100)", "you sent out Tyranitar (341/341)",
                 "weather: Sandstorm (Sand Stream)", "== turn 1 ==", "[chat] Foe Guy (opp): hi gl",
                 "opp's Skarmory used Spikes on your Tyranitar", "your side: Spikes started",
                 "  not very effective", "opp's Skarmory: 82/100 (Sandstorm)", "your Tyranitar: 300/341 burned (brn)"]:
        assert want in text, (want, text)
    assert "upkeep" not in text and "|init" not in text and "title" not in text
    lines = harness.decision_text(dict(turn=2, deadline=30, time=100, p_win=0.62, choices=["move 1 (Rock Slide)",
                                       "move 2 (Earthquake)", "switch 2 (Blissey)"], probs=[0.2, 0.7, 0.1], pick=0,
                                       request=REQUEST), now=110)
    assert lines[0] == "decision (turn 2, 20 s left, P(win) 62%):", lines[0]
    assert lines[1].endswith("move 2 (Earthquake)") and lines[2].endswith("move 1 (Rock Slide)  <- pick"), lines
    assert lines[-1] == "your team: Tyranitar 341/341 (active), Blissey fainted", lines[-1]


def test_run_and_commands():
    harness.WAIT = 1
    tmp = tempfile.mkdtemp()
    games, dirs = os.path.join(tmp, "games"), os.path.join(tmp, "harness")
    os.makedirs(games)
    fake = os.path.join(tmp, "claude")
    with open(fake, "w") as f:  # records its argv, cwd and stdin, then waits like an agent would
        f.write("#!/bin/sh\necho \"$@\" > argv.txt\npwd > cwd.txt\ncat > stdin.txt\nexec sleep 30\n")
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
    bot = FakeBot()
    args = type("A", (), dict(port=bot.port, games_dir=games, dir=dirs, mode="propose", claude=fake,
                              model="m", effort="low", max_budget_usd=0.0))()
    h = harness.Harness(args)
    t = threading.Thread(target=h.session, daemon=True)
    t.start()
    until(lambda: bot.mode == "propose", "propose set")
    rd = os.path.join(dirs, ROOM)
    write_log(games, LOG)
    bot.emit(event="battle", room=ROOM, title="glegle merchant vs. Foe Guy", foe="foeguy", mode="propose")
    until(lambda: os.path.exists(os.path.join(rd, "stdin.txt")) and os.path.getsize(os.path.join(rd, "stdin.txt")),
          "agent started")
    time.sleep(0.2)
    meta = json.load(open(os.path.join(rd, "meta.json")))
    assert meta["foe"] == "foeguy" and meta["port"] == bot.port and meta["games_dir"] == games
    ctx = open(os.path.join(rd, "context.md")).read()
    assert open(os.path.join(rd, "stdin.txt")).read() == ctx
    assert "{" not in ctx.split("## Commands")[0] and "foeguy" in ctx and "-m birch.play.harness next" in ctx
    argv = open(os.path.join(rd, "argv.txt")).read()
    assert f"Bash({sys.executable} -m birch.play.harness *)" in argv and "--model m" in argv, argv
    assert os.path.realpath(open(os.path.join(rd, "cwd.txt")).read().strip()) == os.path.realpath(rd)

    bot.emit(event="decision", room=ROOM, rqid=7, turn=1, mode="propose", choices=["move 1 (Rock Slide)",
             "move 2 (Earthquake)"], probs=[0.3, 0.7], pick=1, p_win=0.5, broken=False, deadline=30,
             request=REQUEST, log=[])
    until(lambda: os.path.exists(os.path.join(rd, "decision.json")), "decision.json")
    room = harness.Room(rd)
    out = output(room.next, 1)
    assert "[chat] Foe Guy (opp): hi gl" in out and "move 2 (Earthquake)  <- pick" in out, out
    out = output(room.play)  # plays, then waits for news
    assert "played move 2 (Earthquake)" in out, out
    assert {"cmd": "auto", "room": ROOM, "rqid": 7} in bot.commands
    bot.emit(event="committed", room=ROOM, rqid=7, source="harness", pick=1)
    until(lambda: not os.path.exists(os.path.join(rd, "decision.json")), "decision.json removed")

    room = harness.Room(rd)
    assert output(room.say, "Hi   GL") == "said: hi gl\n"
    assert {"cmd": "raw", "room": ROOM, "text": "hi gl"} in bot.commands
    try:
        room.say("again")
        raise AssertionError("the rate limit let a line through")
    except SystemExit as e:
        assert "apart" in str(e), e
    room = harness.Room(rd)
    assert "nothing yet" in output(room.next, 0.5)

    write_log(games, LOG2 + ["|win|glegle merchant"])
    bot.emit(event="end", room=ROOM, result="win")
    until(lambda: os.path.exists(os.path.join(rd, "end.json")), "end.json")
    out = output(harness.Room(rd).next, 1)
    assert "== game over: glegle merchant won ==" in out and "the game is over: win" in out, out
    assert "your Tyranitar: 300/341 burned" in out and "hi gl" not in out, out  # only what's new

    bot.close_events()
    t.join(5)
    assert not t.is_alive()
    for p in h.agents.values():
        p.terminate()
    h.set_modes("auto")
    assert bot.mode == "auto"
    assert len(open(os.path.join(rd, "events.jsonl")).readlines()) == 4


if __name__ == "__main__":
    test_render()
    test_run_and_commands()
    print("ok")

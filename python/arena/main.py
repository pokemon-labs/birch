"""The pkmn.ai arena bot for gen3ou (ADV) (2026-11-28, from ataraxos's
arena/main.py in oak): one game per process over stdin and stdout
(https://pkmn.ai/rules; the arena's side is pkmn/ai's arena/arbiter.ts),
torch-free: the C++ net (birch.nn.cpp), no search, brew's sampling
(play/showdown.py's repick: temperature 1, and with --min-prob 1 every
choice under the uniform probability dropped, the best always kept).

    python -m birch.arena.main --net net.bin [--threads N] [--gpu] [--temperature 1] [--min-prob 1]

The protocol, as the arbiter runs it:
- we print `/ready` once everything is loaded (60 s, or the game is lost);
- stdin then carries `|utm|<packed team>` (ours, read past: the requests
  show the team), the battle's update chunks (our view, no room line),
  each `|request|<JSON>` as its own line after its chunk, and after each
  request that wants a choice, `|inactive|Time left: X sec this turn | ...`;
- we answer such a request with one line, a bare choice (`move 1`,
  `switch 3`, `default`), flushed, after one optional `/info <JSON>` line
  (2026-11-27, pkmn.ai's search telemetry: see info_line); nothing else
  goes to stdout (logs go to stderr, 16 KiB head + 48 KiB tail of which the
  account page keeps for a diagnostic game);
- an `|error|` right after our choice means it was refused, and the
  arbiter sends the request again (3 `[Invalid choice]`s on one request
  lose the game, so a refused choice isn't sent again for that rqid); the
  game ends with `|win|` or `|tie` and stdin closes.

`/info` per decision: `win` P(W) + P(D)/2 from the net's value head;
`policy` the top 8 of the probabilities the choice was drawn from (after
the temperature and the clip). No search, so no nodes, nps or depth.

Lines are buffered and fed to the Client (src/client.hpp, as
play/showdown.py does a room message) as one chunk when a request comes,
the chunk the sim sent before it. A request is answered once its
`|inactive|` line comes, or SETTLE seconds after it if none does. A
request with one choice is answered without the net (its tokens join the
next decision, as in training). If the client can't read the battle, the
rest of it is played with `default`."""

import argparse
import json
import math
import os
import re
import select
import sys
import time
import traceback

import numpy as np

from birch.client import Client
from birch.nn.cpp import Actor, check_gpu, load

SETTLE = 0.5  # seconds a request waits for its |inactive| line
HERE = os.path.dirname(os.path.abspath(__file__))
INFO_CHARS = 2048  # pkmn.ai's MAX_INFO_LINE_CHARS (server/protocol.ts)
INFO_POLICY = 8  # its MAX_INFO_POLICY_ENTRIES


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class Lines:
    """stdin's lines, with a timeout (select on the raw descriptor, so no
    buffered data hides from it)."""

    def __init__(self, fd=0):
        self.fd, self.buf, self.eof = fd, b"", False

    def get(self, timeout=None):
        """The next line (no newline), None after `timeout` seconds; EOFError
        at the end."""
        end = None if timeout is None else time.monotonic() + timeout
        while b"\n" not in self.buf:
            if self.eof:
                if self.buf:
                    line, self.buf = self.buf, b""
                    return line.decode("utf-8", "replace")
                raise EOFError
            if end is not None:
                left = end - time.monotonic()
                if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                    return None
            chunk = os.read(self.fd, 1 << 16)
            if chunk:
                self.buf += chunk
            else:
                self.eof = True
        line, _, self.buf = self.buf.partition(b"\n")
        return line.decode("utf-8", "replace")


def send(text):
    os.write(1, (text + "\n").encode())


def bare(cmd):
    """The Client's "/choose move 1|rqid" as the arena takes it: "move 1"."""
    if cmd.startswith("/choose "):
        cmd = cmd[len("/choose "):]
    return cmd.split("|", 1)[0]


def info_line(win=None, policy=None, nodes=None, nps=None):
    """The `/info <JSON>` line, or None. pkmn.ai's parseAgentInfoPayload
    drops the whole line on one bad field, so: `win` a finite number in
    [0, 1], `nodes`/`nps` non-negative ints, `policy` 1-8 bare choices to
    numbers in [0, 1] (`policy`: {choice: probability})."""
    out = {}
    if win is not None and math.isfinite(float(win)):
        out["win"] = round(min(1.0, max(0.0, float(win))), 4)
    for key, v in (("nodes", nodes), ("nps", nps)):
        if v is not None and math.isfinite(float(v)) and v >= 0:
            out[key] = int(v)
    top = sorted(((float(p), c) for c, p in (policy or {}).items() if math.isfinite(float(p)) and p > 0),
                 reverse=True)[:INFO_POLICY]
    if top:
        out["policy"] = {c: round(min(1.0, p), 4) for p, c in top}
    for _ in range(2):
        if not out:
            return None
        line = "/info " + json.dumps(out, separators=(",", ":"))
        if len(line) <= INFO_CHARS:
            return line
        out.pop("policy", None)
    return None


def used_probs(logp, temperature=1.0, min_prob=0.0):
    """play/showdown.py's used_probs without the greedy, top_k and ban
    options: the softmax at `temperature` over the legal choices' log-probs,
    then those under `min_prob` / n set to 0 (the best always kept) and the
    rest renormalized."""
    lp = np.array(logp, np.float64)
    if temperature <= 0:
        w = np.zeros(len(lp))
        w[int(np.argmax(lp))] = 1.0
        return w
    w = np.exp((lp - lp.max()) / temperature)
    w /= w.sum()
    if min_prob > 0:
        w[(w < min_prob / len(w)) & (w < w.max())] = 0.0
        w /= w.sum()
    return w


class Game:
    def __init__(self, args, net):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.client = Client()
        self.actor = Actor(net, 1, self.rng)
        self.broken = False
        self.chosen = None  # the choice sent, heard by the bookkeeping once the next line isn't an |error|
        self.sent = None  # the bare choice last sent
        self.rqid = None  # the last request's rqid
        self.refused = set()  # bare choices refused ([Invalid choice]) for request rqid
        self.buffer = []  # the chunk so far
        self.request = None  # the request waiting for its |inactive| line
        self.left = None  # seconds left this turn, from |inactive|
        self.turn = 0
        self.decisions = 0

    def fail(self, where, e):
        if not self.broken:
            log(f"client failed in {where}, playing on with default:", repr(e))
            traceback.print_exc(file=sys.stderr)
        self.broken = True

    def flush(self):
        if self.buffer and not self.broken:
            try:
                self.client.feed("\n".join(self.buffer))
                unknown = self.client.unknown()
                if unknown:
                    log("unknown tags:", unknown)
            except Exception as e:  # noqa: BLE001
                self.fail("feed", e)
        self.buffer = []

    def line(self, line):
        """One stdin line; returns whether the game is over."""
        if self.chosen is not None:
            self.chosen = None
            if line.startswith("|error|"):
                log("refused:", line)
                if "[Invalid choice]" in line and self.sent is not None:
                    self.refused.add(self.sent)
        if line.startswith("|utm|"):
            return False
        if line.startswith("|request|"):
            self.flush()
            self.request = line[len("|request|"):]
            try:
                j = json.loads(self.request) if self.request not in ("", "null") else None
            except ValueError:
                j = {}
            wait = True if j is None else (j.get("wait") if isinstance(j, dict) else False)
            rqid = j.get("rqid") if isinstance(j, dict) else None
            if rqid is None or rqid != self.rqid:
                self.rqid, self.refused = rqid, set()
            if wait:  # the bookkeeping still reads it
                self.answer(self.request)
                self.request = None
            return False
        if line.startswith("|inactive|"):
            m = re.match(r"\|inactive\|Time left: ([\d.]+) sec this turn", line)
            if m:
                self.left = float(m.group(1))
            if self.request is not None:
                self.answer(self.request)
                self.request = None
            return False
        if line.startswith("|error|"):
            log(line)
            return False
        if line.startswith("|turn|"):
            self.turn = int(line[6:]) if line[6:].isdigit() else self.turn
        self.buffer.append(line)
        if line.startswith("|win|") or line == "|tie" or line.startswith("|tie|"):
            self.flush()
            log("ended:", line, f"after {self.decisions} decisions, turn {self.turn}")
            return True
        return False

    def answer(self, text):
        """Decides a request (a wait is only read)."""
        if not self.broken:
            try:
                if not self.client.request(text):
                    return
                if self.client.n == 1:
                    if bare(self.client.choice(0)) in self.refused:
                        log("the one choice was refused for this request: default")
                        return self.send_default()
                    return self.choose(0, self.client.choice(0))
                return self.decide()
            except Exception as e:  # noqa: BLE001
                self.fail("request", e)
        try:
            if json.loads(text).get("wait"):
                return
        except (ValueError, AttributeError):
            pass
        self.send_default()

    def send_default(self):
        self.chosen = None
        self.sent = "default"
        self.left = None
        send("default")

    def decide(self):
        c = self.client
        d = c.take()
        obs = dict(d, battle=np.zeros(1, np.uint32), game=np.zeros(1, np.uint32), player=np.zeros(1, np.uint8))
        tic = time.monotonic()
        _, logp, value = self.actor.act(obs)
        n = int(obs["n"][0])
        used = used_probs(logp[0, :n], self.args.temperature, self.args.min_prob)
        for i in range(n):  # a refused choice isn't sent again for this request
            if bare(c.choice(i)) in self.refused:
                used[i] = 0.0
        if used.sum() <= 0:
            log("every choice was refused for this request: default")
            return self.send_default()
        used /= used.sum()
        pick = int(self.rng.choice(n, p=used))
        p = np.exp(value[0] - value[0].max())
        p /= p.sum()
        win = float(p[2] + 0.5 * p[1])
        self.decisions += 1
        cmd = bare(c.choice(pick))
        info = None
        try:
            policy = {}
            for i in range(n):
                k = bare(c.choice(i))
                policy[k] = policy.get(k, 0.0) + float(used[i])
            info = info_line(win, policy)
        except Exception as e:  # noqa: BLE001 (telemetry only)
            log("no /info:", repr(e))
        log(f"turn {self.turn}: {cmd} ({time.monotonic() - tic:.3f} s, P(win) {p[2]:.2f}, win {win:.2f}, "
            f"left {self.left})")
        self.choose(pick, None, cmd, info)

    def choose(self, i, text=None, cmd=None, info=None):
        self.chosen = i
        self.left = None
        self.sent = cmd if cmd is not None else bare(text)
        if info:
            send(info)
        send(self.sent)


def warm_up(net):
    """One net call on a dummy decision, so the first real one isn't the
    first touch of the weights."""
    from birch._ext import _net
    a = Actor(net, 1)
    obs = {"tokens": np.zeros((1, _net.COLUMNS), np.int16), "offsets": np.array([0, 1], np.int64),
           "request": np.zeros((1, _net.REQUEST_FIELDS), np.int16),
           "state": np.zeros((1, _net.STATE_FIELDS), np.int16), "choices": np.zeros((1, _net.CHOICES), np.uint8),
           "n": np.ones(1, np.uint8), "battle": np.zeros(1, np.uint32), "game": np.zeros(1, np.uint32),
           "player": np.zeros(1, np.uint8)}
    a.act(obs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default=os.path.join(HERE, "net.bin"), help="birch.nn.export's weight file")
    default_threads = min(8, int(os.environ.get("OMP_NUM_THREADS", "8") or 8))
    ap.add_argument("--threads", type=int, default=default_threads, help="the net's threads")
    ap.add_argument("--temperature", type=float, default=1.0, help="sampling temperature (0: greedy)")
    ap.add_argument("--min-prob", type=float, default=1.0,
                    help="probabilities under this / the number of choices go to 0 (1: under uniform; 0: off)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=False,
                    help="the net on the GPU (Metal; checked against the CPU at startup, the CPU if it fails)")
    a = ap.parse_args(argv)
    if a.seed is None:
        a.seed = int.from_bytes(os.urandom(8), "little") >> 2
    tic = time.monotonic()
    net = load(a.net, a.threads)
    if a.gpu:
        t_gpu = time.monotonic()
        ok, how = check_gpu(net)
        log(f"gpu {'on' if ok else 'off'}: "
            + (f"max difference from the CPU {how:.1e}" if isinstance(how, float) else how)
            + f" ({time.monotonic() - t_gpu:.1f} s)")
    warm_up(net)
    log(f"loaded in {time.monotonic() - tic:.1f} s ({a.threads} threads, net on the {'GPU' if net.gpu else 'CPU'}, "
        f"temperature {a.temperature}, min prob {a.min_prob})")
    send("/ready")
    game = Game(a, net)
    lines = Lines()
    try:
        while True:
            line = lines.get(SETTLE if game.request is not None else None)
            if line is None:  # no |inactive| after the request: answer anyway
                game.answer(game.request)
                game.request = None
                continue
            if game.line(line):
                break
    except EOFError:
        log("stdin closed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""birch's brew on the pkmn.ai arena (2026-11-27): one Gen 3 OU game per
process over stdin and stdout (https://pkmn.ai/llms.txt; the arena's side is
pkmn/ai's arena/arbiter.ts), the net alone, no search, picking as the ladder
bot does (python/play/showdown.py with --temperature 1 --min-prob 1: the
softmax at the temperature, the choices under min_prob / n dropped, a draw).
Modelled on oak's ataraxos/arena/main.py (magpie, Gen 1).

    python -m birch.arena.main --weights brew.npz [--threads N] [--temperature T] [--min-prob P]

`--weights`: tools/arena/export_weights.py's file (a checkpoint's EMA state
dict and its size name), loaded into birch.nn.causal.make_net.

The protocol, as the arbiter runs it:
- we print `/ready` once everything is loaded (60 s, or the game is lost);
- stdin then carries `|utm|<packed team>` (ours, read past: the requests
  show the team), the battle's update chunks (our view, no room line),
  each `|request|<JSON>` as its own line after its chunk, and after each
  request that wants a choice, `|inactive|Time left: X sec this turn | ...`;
- we answer such a request with one line, a bare choice (`move 1`,
  `switch 3`, `default`), after one `/info <JSON>` line (info_line:
  `win` P(W) + P(D)/2 from the value head, `policy` the top 8 of the
  probabilities the pick was drawn from); nothing else goes to stdout:
  fd 1 is pointed at stderr at the start and the protocol has its own copy
  of it, so a stray print (Python's or C++'s) can't become a choice;
- an `|error|` right after our choice means it was refused, and the
  arbiter sends the request again (3 `[Invalid choice]`s on one request
  lose the game, so a refused choice isn't sent again for that rqid); the
  game ends with `|win|` or `|tie` and stdin closes.

Lines are buffered and fed to the Client (src/client.hpp) as one chunk when
a request comes, the chunk the sim sent before it. A request is answered
once its `|inactive|` line comes, or SETTLE seconds after it if none does.
The Client reads our choices from the log, as on the ladder (there's no
Client.choose, unlike oak's). A request with one choice is answered without the
net (its tokens join the next decision, as in training). If the client
can't read the battle, the rest of it is played with `default`."""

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

SETTLE = 0.5  # seconds a request waits for its |inactive| line
INFO_CHARS = 2048  # pkmn.ai's MAX_INFO_LINE_CHARS (server/protocol.ts)
INFO_POLICY = 8  # its MAX_INFO_POLICY_ENTRIES
PROTOCOL_FD = 1  # main() moves it off fd 1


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
    os.write(PROTOCOL_FD, (text + "\n").encode())


def bare(cmd):
    """The Client's "/choose move 1|rqid" as the arena takes it: "move 1"."""
    if cmd.startswith("/choose "):
        cmd = cmd[len("/choose "):]
    return cmd.split("|", 1)[0]


def used_probs(logp, temperature=1.0, greedy=False, top_k=0, ban=(), min_prob=0.0):
    """python/play/showdown.py's, unchanged: the probabilities a pick is
    drawn from, given the policy's log-probabilities over the legal choices
    [n]: one-hot on the best when greedy, else the softmax at `temperature`
    over the `top_k` best (0: all), the choices in `ban` left out, then those
    under `min_prob` / n set to 0 and the rest renormalized (the best always
    kept; 0: none pruned)."""
    lp = np.array(logp, np.float64)
    for i in ban:
        if 0 <= i < len(lp):
            lp[i] = -np.inf
    if not np.isfinite(lp).any():
        raise ValueError("every choice banned")
    if greedy or temperature <= 0:
        w = np.zeros(len(lp))
        w[int(np.argmax(lp))] = 1.0
        return w
    if top_k:
        lp[np.argsort(-lp)[top_k:]] = -np.inf
    w = np.exp((lp - lp.max()) / temperature)
    w /= w.sum()
    if min_prob > 0:
        w[(w < min_prob / len(w)) & (w < w.max())] = 0.0
        w /= w.sum()
    return w


def p_win(value):
    """showdown.py's p_win: P(win), a draw worth 1/2, from the (loss, draw,
    win) logits."""
    v = np.asarray(value, np.float64)
    p = np.exp(v - v.max())
    p /= p.sum()
    return float(p[2] + p[1] / 2)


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


class Game:
    """`client`: a birch.client.Client; `net`: act(obs) -> (log-probs [n]
    over the legal choices, value logits [3]) as numpy (load's Net)."""

    def __init__(self, client, net, rng, temperature=1.0, min_prob=1.0):
        self.client, self.net, self.rng = client, net, rng
        self.temperature, self.min_prob = temperature, min_prob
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
        if self.chosen is not None:  # birch's Client reads our choices from the log (no choose())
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
                if self.client.n == 1:  # answered without the net, as in training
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
        lp, value = self.net.act(obs)
        n = c.n
        lp = np.asarray(lp, np.float64)[:n]
        w = used_probs(lp, self.temperature, min_prob=self.min_prob)
        pick = int(self.rng.choice(n, p=w))
        cmds = [bare(c.choice(i)) for i in range(n)]
        how = "net"
        if cmds[pick] in self.refused:
            order = np.lexsort((-lp, -w))  # by the used probability, then the policy's
            alt = [int(i) for i in order if cmds[int(i)] not in self.refused]
            log(f"{cmds[pick]} was refused for this request:", f"playing {cmds[alt[0]]}" if alt else "default")
            if not alt:
                return self.send_default()
            pick, how = alt[0], "net, refused before"
        self.decisions += 1
        info, win = None, p_win(value)
        try:
            policy = {}
            for i in range(n):
                policy[cmds[i]] = policy.get(cmds[i], 0.0) + float(w[i])
            info = info_line(win, policy)
        except Exception as e:  # noqa: BLE001 (telemetry only)
            log("no /info:", repr(e))
        ms = 1000 * (time.monotonic() - tic)
        log(f"turn {self.turn}: {cmds[pick]} ({how}, {ms:.0f} ms, p {w[pick]:.2f}, win {win:.2f}, left {self.left})")
        self.choose(pick, None, cmds[pick], info)

    def choose(self, i, text=None, cmd=None, info=None):
        self.chosen = i
        self.left = None
        self.sent = cmd if cmd is not None else bare(text)
        if info:
            send(info)
        send(self.sent)


def load(path, threads):
    """The policy from export_weights.py's file as act(obs) -> numpy
    (log-probs [n], value logits [3]); torch and birch load here."""
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from birch.nn.causal import SIZES, make_actor, make_net

    z = np.load(path)
    size = str(z["__size__"])
    state = {k: torch.from_numpy(z[k].copy()) for k in z.files if k != "__size__"}
    policy = make_net(SIZES[size]).to("cpu").eval()
    policy.load_state_dict(state)  # strict: every key, every shape

    class Net:
        def __init__(self):
            self.actor = make_actor(policy, 1, "cpu", amp=False)

        def act(self, obs):
            with torch.no_grad():
                _, logp, value = self.actor.act(obs)
            return logp[0].float().numpy(), value[0].float().numpy()

    return Net, size


def warm_up(Net):
    """One decision of a throwaway actor on a dummy observation, so the
    first real one isn't the first touch of the weights."""
    from birch.nn import CHOICES, COLUMNS, REQUEST_FIELDS, STATE_FIELDS

    obs = {"tokens": np.zeros((1, COLUMNS), np.int16), "offsets": np.array([0, 1], np.int64),
           "request": np.zeros((1, REQUEST_FIELDS), np.int16), "state": np.zeros((1, STATE_FIELDS), np.int16),
           "choices": np.zeros((1, CHOICES), np.uint8), "n": np.full(1, 2, np.uint8),
           "battle": np.zeros(1, np.uint32), "game": np.zeros(1, np.uint32), "player": np.zeros(1, np.uint8)}
    lp, value = Net().act(obs)
    return np.isfinite(lp[:2]).all() and np.isfinite(value).all()


def main(argv=None):
    global PROTOCOL_FD
    # the protocol's own copy of stdout; fd 1 (and Python's stdout) become stderr
    PROTOCOL_FD = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="tools/arena/export_weights.py's file")
    ap.add_argument("--threads", type=int, default=2, help="torch's intra-op threads")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--min-prob", type=float, default=1.0, help="choices under this / n dropped (the best kept)")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args(argv)
    tic = time.monotonic()
    Net, size = load(a.weights, a.threads)
    import birch.client

    try:
        ok = warm_up(Net)
        log("warm-up:", "ok" if ok else "non-finite outputs")
    except Exception as e:  # noqa: BLE001
        log("warm-up failed:", repr(e))
        traceback.print_exc(file=sys.stderr)
    seed = a.seed if a.seed is not None else int.from_bytes(os.urandom(8), "little")
    game = Game(birch.client.Client(), Net(), np.random.default_rng(seed), a.temperature, a.min_prob)
    log(f"loaded {size} in {time.monotonic() - tic:.1f} s ({a.threads} threads, temperature {a.temperature}, "
        f"min_prob {a.min_prob})")
    send("/ready")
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

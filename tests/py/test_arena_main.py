"""python/arena/main.py's Game with a fake client and net (no torch, no
build): the sampling, /info, the refused-choice guard, waits and forced
choices. INFO_OUT (env): a file to append every /info line to, for a
check against pkmn.ai's own validator (server/protocol.ts)."""

import importlib.util
import json
import os
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("arena_main", HERE / "python" / "arena" / "main.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

OUT = []
m.send = OUT.append
CMDS = ["move 1", "move 2", "move 3", "move 4", "switch 2", "switch 3", "switch 4", "switch 5", "switch 6"]
INACTIVE = "|inactive|Time left: 150.0 sec this turn | 150.0 sec total | 0.0 sec grace"
INVALID = "|error|[Invalid choice] Can't move: blah"


class FakeClient:
    def __init__(self, n):
        self.n, self.chosen = n, []

    def feed(self, text):
        pass

    def unknown(self):
        return []

    def request(self, text):  # Client::request: false for a wait
        return not json.loads(text).get("wait")

    def take(self):
        return {"n": np.array([self.n], np.uint8)}

    def choice(self, i):
        assert 0 <= i < self.n, i
        return f"/choose {CMDS[i]}|7"

    def __getattr__(self, name):  # birch's Client has only feed request choice revealed viewer unknown take
        raise AttributeError(name)


class FakeNet:
    def __init__(self, lp):
        self.lp = np.full(9, -1e9, np.float32)
        self.lp[: len(lp)] = lp
        self.value = np.log(np.array([0.2, 0.1, 0.7], np.float32))  # loss, draw, win

    def act(self, obs):
        return self.lp, self.value


def game(lp, seed=0, **kw):
    lp = np.log(np.asarray(lp, np.float64) / np.sum(lp))
    return m.Game(FakeClient(len(lp)), FakeNet(lp), np.random.default_rng(seed), **kw)


def step(g, *lines):
    OUT.clear()
    for line in lines:
        assert not g.line(line)
    save_infos(OUT)
    return list(OUT)


def save_infos(lines):
    path = os.environ.get("INFO_OUT")
    if path:
        with open(path, "a") as f:
            f.writelines(x + "\n" for x in lines if x.startswith("/info "))


def req(rqid, wait=False):
    return "|request|" + json.dumps({"rqid": rqid, "wait": True} if wait else {"rqid": rqid, "active": []})


def test_used_probs_is_showdowns():
    # min_prob 1 drops what's under 1/n (the best kept); temperature 1 is the softmax
    w = m.used_probs(np.log([0.6, 0.3, 0.06, 0.04]), 1.0, min_prob=1.0)
    assert np.allclose(w, [2 / 3, 1 / 3, 0, 0])
    assert np.allclose(m.used_probs(np.log([0.5, 0.5]), 1.0, min_prob=1.0), [0.5, 0.5])


def test_info_and_pick():
    g = game([0.6, 0.3, 0.06, 0.04])
    out = step(g, "|turn|1", req(7), INACTIVE)
    assert len(out) == 2 and out[0].startswith("/info ") and out[1] in ("move 1", "move 2")
    info = json.loads(out[0][6:])
    assert abs(info["win"] - 0.75) < 1e-4  # P(W) + P(D) / 2
    assert info["policy"] == {"move 1": 0.6667, "move 2": 0.3333}  # the probabilities drawn from
    assert "nodes" not in info and "depth" not in info


def test_picks_follow_used_probs():
    counts = {"move 1": 0, "move 2": 0}
    for s in range(400):
        out = step(game([0.6, 0.3, 0.06, 0.04], seed=s), req(1), INACTIVE)
        counts[out[1]] += 1  # never move 3 or 4
    assert 220 < counts["move 1"] < 310


def test_policy_top_8():
    g = game(np.arange(9, 0, -1))
    out = step(g, req(2), INACTIVE)
    info = json.loads(out[0][6:])
    assert len(info["policy"]) <= 8 and len(out[0]) <= m.INFO_CHARS


def test_refused_not_resent():
    g = game([0.6, 0.3, 0.1])
    first = step(g, req(7), INACTIVE)[-1]
    second = step(g, INVALID, req(7), INACTIVE)[-1]
    third = step(g, INVALID, req(7), INACTIVE)[-1]
    assert len({first, second, third}) == 3
    out = step(g, "|turn|2", req(8), INACTIVE)
    assert not g.refused and not g.broken and out[-1] in CMDS


def test_all_refused_default():
    g = game([0.5, 0.5])
    step(g, req(5), INACTIVE)
    step(g, INVALID, req(5), INACTIVE)
    assert step(g, INVALID, req(5), INACTIVE) == ["default"]


def test_forced_and_wait():
    g = game([1.0])
    assert step(g, req(4), INACTIVE) == ["move 1"]
    assert step(g, INVALID, req(4), INACTIVE) == ["default"]
    assert step(game([0.5, 0.5]), req(9, wait=True)) == []


def test_info_line_edges():
    assert m.info_line() is None
    assert m.info_line(win=float("nan")) is None
    assert json.loads(m.info_line(win=1.7)[6:])["win"] == 1.0
    big = m.info_line(win=0.5, policy={"move " + "9" * 400 + str(i): 0.1 for i in range(8)})
    assert big is not None and "policy" not in json.loads(big[6:])
    save_infos([m.info_line(win=0.0, policy={"move 1": 1.0}), m.info_line(win=1.0, policy={"switch 6": 1e-7})])


if __name__ == "__main__":
    import sys

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} passed")
    sys.exit(0)

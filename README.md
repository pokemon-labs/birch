# Birch

Tools for Gen III singles on Pokémon Showdown: self-play reinforcement
learning, and later test-time search and ladder play. Built on
[hoenn](https://github.com/pokemon-labs/hoenn), a header-only Gen III
engine, expected at `~/hoenn`.

The agent sees only what a Showdown player sees: its own view of the
battle log, and the `|request|` (its legal choices and its own side). In
training, both come from a true hoenn battle; on the ladder, from
Showdown's text. Everything between them and the net is in `src/`.

Work in progress. Self-play training runs on a 4090: the HistoryNet
learned to beat random and the MaxDamage baseline, and a smaller causal
net is training now. A draft bot plays the policy on Showdown. The model
that infers the foe's hidden sets has its parts (`src/model/`) but no
tracker joining them. The design and the decisions behind it are in
[CLAUDE.md](CLAUDE.md).

## Layout

| Directory | What |
| --- | --- |
| `src/` | The pipeline from the log and request to the net: `obs.hpp` (log messages), `bookkeeping.hpp` (state the log determines), `text_parser.hpp` (Showdown text to hoenn's log), `request_data.hpp`, `tokens.hpp` and `state_tokens.hpp` (the net's input), `env.hpp` (lockstep self-play), `client.hpp` (a Showdown room to the same input) |
| `src/model/` | Pieces of the hidden-set model: item, ability and move domains, the fine stat model and spread sampler, learnsets, and a port of Showdown's team validator (`validator_data.hpp` is generated; don't read it) |
| `tools/` | Checkers, each a standalone program that tests one header against hoenn or Showdown (`check_*.cpp`), plus experiments and the Node scripts that generate data |
| `nn/` | Training in Python: `train.py` (the loop), `actor.py`, `buffer.py`, `policy.py` + `history_net.py` (the HistoryNet), `causal_net.py` + `causal_actor.py` (the small causal net), `matchup.py` (team vs team), `teams.py` and `pairs.py` (team pool, per-pair records), `agents.py` and `h2h.py` (baselines, checkpoint matches), `showdown.py` and `botctl.py` (the Showdown bot and its control CLI), `birch_env.cpp` and `birch_client.cpp` (the C++ bindings), `test_*.py` |
| `nn/sizing/` | Network size and speed estimates, and the scripts behind them |
| `nn/box/` | Scripts for a rented GPU box |
| `docs/` | Notes on prior work (Ataraxos, Metamon), the training survey, old tracker notes |

## Building

C++20 with g++-14 or newer; no build system. Each tool is one file:

```sh
g++-14 -std=c++20 -O2 -I ~/hoenn/src -I src -I tools tools/check_text_parser.cpp -o check_text_parser
./check_text_parser 20000 1    # games, seed
```

The Python module, and the tests (torch is in `~/oak/.venv`):

```sh
g++-14 -std=c++20 -O2 -fopenmp -shared -fPIC $(python3 -m pybind11 --includes) \
  -I ~/hoenn/src -I src -I tools nn/birch_env.cpp \
  -o nn/birch_env$(python3-config --extension-suffix)
~/oak/.venv/bin/python nn/test_train.py ~/hoenn/teams/ou/sample-teams.txt
```

`nn/box/setup.sh` builds the env and runs the core nn tests (not
`test_agents`, `test_matchup`, `test_compile` or `test_causal`).
`nn/birch_client.cpp` builds the same way, for the bot.

## Where to start reading

1. CLAUDE.md, "The goal": the pipeline diagram.
2. `src/obs.hpp`, then `src/bookkeeping.hpp`: how the log is read.
3. `src/env.hpp` and `nn/train.py`: self-play and the training loop.
4. CLAUDE.md, "The model", before anything in `src/model/`.

# Birch

Tools for Gen III singles on Pokémon Showdown: self-play reinforcement
learning, and later test-time search and ladder play. Built on
[hoenn](https://github.com/pokemon-labs/hoenn), a header-only Gen III
engine, expected at `~/hoenn`.

The agent sees only what a Showdown player sees: its own view of the
battle log, and the `|request|` (its legal choices and its own side). In
training, both come from a true hoenn battle; on the ladder, from
Showdown's text. Everything between them and the net is in `src/`.

Work in progress. Training runs end to end on CPU but hasn't learned
anything yet; the model that infers the foe's hidden sets has its parts
(`src/model/`) but no tracker joining them. The design and the decisions
behind it are in [CLAUDE.md](CLAUDE.md).

## Layout

| Directory | What |
| --- | --- |
| `src/` | The pipeline from the log and request to the net: `obs.hpp` (log messages), `bookkeeping.hpp` (state the log determines), `text_parser.hpp` (Showdown text to hoenn's log), `request_data.hpp`, `tokens.hpp` (the net's input), `env.hpp` (lockstep self-play) |
| `src/model/` | Pieces of the hidden-set model: item, ability and move domains, the fine stat model and spread sampler, learnsets, and a port of Showdown's team validator (`validator_data.hpp` is generated; don't read it) |
| `tools/` | Checkers, each a standalone program that tests one header against hoenn or Showdown (`check_*.cpp`), plus experiments and the Node scripts that generate data |
| `nn/` | Training in Python: `train.py` (the loop), `actor.py`, `buffer.py`, `policy.py` + `history_net.py` (the net), `teams.py` (team pool), `birch_env.cpp` (the C++ binding), `test_*.py` |
| `nn/sizing/` | Network size and speed estimates, and the scripts behind them |
| `nn/box/` | Scripts for a rented GPU box |
| `docs/` | Notes on prior work (Ataraxos, Metamon), the training survey, the GPU plan, old tracker notes |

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

`nn/box/setup.sh` does both and runs every nn test.

## Where to start reading

1. CLAUDE.md, "The goal": the pipeline diagram.
2. `src/obs.hpp`, then `src/bookkeeping.hpp`: how the log is read.
3. `src/env.hpp` and `nn/train.py`: self-play and the training loop.
4. CLAUDE.md, "The model", before anything in `src/model/`.

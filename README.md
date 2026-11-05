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
| `birch/` | The Python package: `nets/` (the causal net: `causal_net.py`, `causal_actor.py`, and the line and update encoders in `policy.py`, `history_net.py`, `move_net.py`), `rl/` (`train.py`, `buffer.py`, `metrics.py`, `teams.py` for Exp3 and pair records), `eval/` (`agents.py`, `h2h.py`, `pairs.py`), `play/` (`showdown.py`, `botctl.py`), `_ext/` (the C++ bindings `birch_env.cpp`, `birch_client.cpp` and `birch_teams.cpp`). Run as `python -m birch.rl.train` from the repo root |
| `tests/cpp/` | Checkers, each a standalone program that tests one header against hoenn or Showdown (`check_*.cpp`), and `fuzz_validator.cjs` |
| `tests/py/` | The Python tests (`test_*.py`) |
| `experiments/` | One-off C++ programs: `rollout_spreads`, `ban_resolution`, `check_divergence` |
| `codegen/` | Node scripts that generate `src/model/learnsets.hpp` and `validator_data.hpp` from Showdown |
| `box/` | Scripts for a rented GPU box |
| `teams/` | Team pools (`teams/README.md`): `ladder/` for the Showdown bots, `selfplay/` the training corpus |
| `docs/` | Notes on prior work (Ataraxos, Metamon), the training survey, old tracker notes, the feasible spreads doc |

## Building

C++20 with g++-14 or newer. CMake builds every checker, experiment and binding (`cmake -B build && cmake --build build -j`), or build one file by hand:

```sh
g++-14 -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tests/cpp/check_text_parser.cpp -o check_text_parser
./check_text_parser 20000 1    # games, seed
```

The Python modules by hand (or `pip install -e .`, or the CMake build, which puts them in `birch/_ext/`), and the tests (torch is in `~/oak/.venv`):

```sh
g++-14 -std=c++20 -O2 -fopenmp -shared -fPIC $(python3 -m pybind11 --includes) \
  -I ~/hoenn/src -I src birch/_ext/birch_env.cpp \
  -o birch/_ext/birch_env$(python3-config --extension-suffix)
~/oak/.venv/bin/python tests/py/test_causal.py ~/hoenn/teams/ou/sample-teams.txt
```

`box/setup.sh` builds both bindings and runs the core Python tests (not `test_agents` or `test_compile`).
`birch/_ext/birch_client.cpp` builds the same way, for the bot, and
`birch/_ext/birch_teams.cpp`, for stats on a team file.

## Where to start reading

1. CLAUDE.md, "The goal": the pipeline diagram.
2. `src/obs.hpp`, then `src/bookkeeping.hpp`: how the log is read.
3. `src/env.hpp` and `birch/rl/train.py`: self-play and the training loop.
4. CLAUDE.md, "The model", before anything in `src/model/`.

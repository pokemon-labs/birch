# The release binary (draft, 2026-11-09)

A CLI binary for the community: a meme-team pilot with the net and teams
baked in. A Showdown server owner runs it on the same machine as their
server, and remote users challenge it there or meet it on that server's
ladder. It does what `python/play/showdown.py` does, with fewer options.
Nothing here is decided unless marked **the user's**.

The user's, so far:
- One binary with no runtime dependencies.
- The weights and teams are baked in.
- The forward pass is handwritten (no ONNX).
- The network layer is custom C++ (`src/net/`).
- Its only inputs are the login and the mode (accept or ladder), plus the local port.
- It connects only to a Showdown server on the same machine (2026-11-09), with no server URL parameter.
- Showdown staff must be able to identify it, to ban unregistered bot use.

## 1. The forward pass (built)

- **`src/infer/net.hpp`**: CausalPolicy and CausalActor in plain C++, at one decision a step, in float32 on the CPU.
  - `Weights::parse(bytes)` reads the weights, and `Net` reads them by name and shape.
  - Each battle has a `Session`, which holds the causal layers' ring of keys and values.
  - `Session::decide(tokens, request, state, choices, n)` takes exactly what `Client::take` gives and returns the logits and the (loss, draw, win) value logits.
- **`python/play/export_net.py`**: writes a checkpoint's EMA weights to the file `net.hpp` reads: every float tensor, as float32, by name.
- **`tests/py/test_infer.py`** with **`tools/experiments/check_infer.cpp`**: compares the C++ against torch's CausalActor (CPU, fp32) on self-play games.
  - The test net is small but perturbed everywhere.
  - Its window of 5 makes the ring wrap, and `max_lines` 8 cuts long updates (67 of 1,089 updates were cut).
  - Result: 1,089 decisions, max |Δ log-prob or value logit| = 1.4e-6.

Not done:
- Baking the weights in. The loader takes a byte span, so an `.incbin` / `#embed` of the file drops straight in.
- fp16 storage: cs2 is 8.6M params, so 34 MB as float32 or 17 MB as fp16, upcast at load.
- Speed on the real cs2 size. The C++ is unvectorised, at one decision every few seconds; I expect it to be milliseconds, but it is unmeasured.
- The battle loop that ties `src/net/` and `client.hpp` to `Session`.

## 2. The CLI (the user's shape, 2026-11-09; `tools/release/pilot.cpp`)

```
pilot [--port N] [--login FILE] accept    accept gen3ou challenges; reject other formats
pilot [--port N] [--login FILE] ladder    queue for gen3ou, one game at a time
pilot teams [N]                           the baked teams, numbered; with N, team N's
                                          paste in the file's order (no connection)

--port   the local server's port; default 8000 (pokemon-showdown's config-example.js)
--login  a file: the name, then the password (empty or missing: an unregistered name)
```

There are no other modes ("pilot" is a placeholder name). Built so far: argument parsing and `teams`; `accept` and `ladder` wait on the battle loop.

**Local only.**
- The server is always `ws://127.0.0.1:PORT/showdown/websocket`, as plain ws with no TLS. A local server listens on plain HTTP, and its default `bindaddress` 0.0.0.0 includes loopback.
- An owner who binds to one external address only would have to add 127.0.0.1. This is unhandled.
- With no address parameter, the binary can't be pointed at the main server.

**Logging in on a local server.**
- **Default config.** A server on `config-example.js` checks login tokens against play.pokemonshowdown.com's public key (`loginserver`, `loginserverpublickey`), so:
  - A name with a password gets its assertion from the main login server's `api/login`. `src/net/login.hpp` does this already.
  - An unregistered name gets its assertion from `action.php?act=getassertion`, which is also built.
  - The binary's only connection off the machine is this one HTTPS request at login.
- **`noguestsecurity` servers** (a development setting) accept `/trn NAME,0,` with no token, except for trusted names (`server/users.ts` validateToken).
  - Plan: for a name with no password, try `/trn NAME,0,` first. On `|nametaken|`, fetch the assertion from the main login server.
  - That way a dev server needs no network, and a default server costs one failed attempt.
- **A server with its own login server and key** isn't supported. Its tokens come from somewhere the binary doesn't know.

**Teams.**
- `teams N` prints the file's text in the file's order.
- Every `/utm` sends `pack(fingerprint(sets))`, the sorted order (§3.1).

What each showdown.py option becomes:

| showdown.py | binary | why |
|---|---|---|
| `--ckpt`, `--weights` | gone, baked | the user's |
| `--teams` | gone, baked; a random baked team per game | the net plays only its licensed teams |
| `--team-request` | **gone** | a foe's team is unlicensed, so the net would play it near-uniformly |
| `--server`, `--server-url` | gone: always 127.0.0.1, `--port` only | the user's |
| `--login` | `--login` | the user's; not a password flag, so it stays out of `ps` and shell history |
| `--ladder` | the `ladder` mode | the user's |
| `--accept-from`, `--challenge`, `--schedule`, `--games` | gone | the user's: accept and ladder only |
| `--delay 2,5`, `--leave-after 5`, `--idle-timer 20`, `--play-faster-threshold 0.1` | fixed at these values | pacing isn't a user's knob |
| `--ladder-delays` | fixed (0.1 min) | |
| `--temperature 1`, `--min-prob 0` | fixed at the chungus bot's | |
| `--avatar` | fixed, or the account's own (open) | |
| `--chat` | fixed `off` (open) | `redacted` is fun, but it spams |
| `--games-dir` (room logs) | gone, or `--log DIR` (open) | useful for bug reports |
| `--control-port`, `--mode`, `--deadline` (the harness) | gone | |
| `--search-*` | gone | the release plays the net alone |
| `--threads`, arena | gone | |
| SIGTERM / SIGINT | kept: `/cancelsearch`, then quit | |

Open choices:
1. **Concurrent battles in `accept`.** showdown.py takes any number. I recommend a cap of 3.
2. **Team choice.** A random baked team per game, or a `--team NAME` option, which makes `teams` worth having. I recommend both: random by default, with `--team` to pick.
3. **Avatar and chat**, both fixed:
   - The avatar: leave the account's own, or set one. I recommend leaving the account's own.
   - The chat: a fixed `off`, or one fixed greeting. A visible greeting is also a fingerprint (§3.3).
4. **Name.** `pilot` is a placeholder.

## 3. Fingerprints (the order is the user's; written for main's staff, before local-only)

Checked against `~/pokemon-showdown` (the 2026-10-05 checkout):

- **Choices are normalised before staff see them.** The battle's input log records `side.getChoice()`, rebuilt as `move <moveid>` / `switch <n>` (`sim/battle.ts:3011`, `sim/side.ts:323`), so how we spell `/choose` leaves no trace.
- **Teams are repacked.** `/utm` and ladder teams go through `validateTeam`, which returns `Teams.pack(Teams.unpack(team))` (`server/team-validator-async.ts:17-43`), so explicit defaults (`|100|`, `31,31,...`) and field formatting are erased.
- **The repacked team survives.** It is what the battle's `>player` line carries into the input log, with its EV values, slot order, move order and nicknames intact.
- **Staff can read the input log.** `/exportinputlog` (`server/chat-commands/core.ts:822`) gives it without the players' consent to anyone with `forcewin`, and with consent otherwise. It works only after the battle ends, while the room exists. Which ranks hold `forcewin` on main I have not checked.

### 3.1 Slot and move order (the user's, 2026-11-09; built)

The fingerprint is the order `/utm` sends:
- the lead stays first;
- the other five are sorted by Showdown species ID;
- each set's moves are sorted by Showdown move ID.

Built in `src/release/teams.hpp`:
- `read_teams` reads the baked text.
- `fingerprint` sorts, and `pack` packs.
- `list` / `paste` print, and both use the file's own text, so the binary never prints the sorted order.

Checks:
- `tests/cpp/check_release_teams`:
  - every set is kept;
  - the lead stays;
  - the rest and the moves are sorted;
  - the paste reads back to the file's sets.
- In-file order differs from sorted order in all 134 teams, both in species order and in some set's move order.
- The packs in file order equal `team_request.pack`'s on all 134 teams.
- Showdown's gen3ou validator (local checkout) accepts 132 sorted teams, and the order survives its repack on all 132. The other 2 fail with or without sorting, on One Boost Passer Clause (Smeargle with Baton Pass and two boosting moves): "Copy of cancer volcelebi" and "drum pass smeargle blaziken".

Cost: the request lists the sorted order, and the net reads its moves and party slots by position.
- `drm.signature` sorts both, so a sorted team stays licensed.
- But ax2000 and axu trained on the file's order, so the net should be trained on sorted teams. The baked file stays unsorted: it is what `teams N` prints.

EV dust (the earlier proposal) is dropped.

### 3.2 Messages the user can't see (the user's idea): not recommended as asked

- **Some replies go to one connection only.** `/cmd userdetails`, `/cmd roomlist` and error replies go only to the connection that sent them, so another tab on the same account sees nothing.
- **Nothing on the server records them**, so staff can't see them either. A tag sent this way identifies the bot only if Showdown adds logging for it, and once Showdown is cooperating, a registered-bot list is simpler.
- **PMs don't work.** A PM, including one to a staff account, is echoed to all the sender's connections.
- Verdict: this channel exists, but it needs a server change to be useful.

### 3.3 Visible tells (optional, for the public)

- A fixed avatar.
- A one-line greeting at battle start.
- A required name suffix (the binary refuses other names).

All are visible to everyone and trivially stripped by editing strings, but they make honest use legible.

### 3.4 Already there

The meme teams themselves, and timing drawn from uniform(2, 5) s with a 0.5 s settle. These are statistical and weak.

**Decided:** slot and move order (3.1). 3.2 is dropped unless staff ask for it; 3.3 is still open.

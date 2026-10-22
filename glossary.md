# Glossary

Terms that mean something specific in this project, or something narrower
than usual. Standard terms aren't listed; look them up elsewhere.

## Showdown and the player's view

- **Log**: the battle's protocol messages (`|move|`, `|-damage|`, ...).
  Binary in hoenn (`protocol.hpp`); `format.hpp` turns it into Showdown
  text.
- **Split**: Showdown's `|split|pN` triplets, which give one player the
  exact HP line and everyone else the percentage. A player's **split log**
  is their filtered stream.
- **View** (`view(p)`): our byte-level version of the split filter
  (hoenn's `protocol::View`, `view.hpp`). It also hides what Showdown hides from a
  player: the foe's hidden counters, the foe's Pressure.
- **Request**: Showdown's `|request|` JSON: the legal choices and a
  snapshot of the player's own side.
- **Choice**: one legal action, a move slot or a switch target (hoenn's
  word, and Showdown's `/choose`).
- **Set**: one Pokémon's species, item, ability, moves, nature, EVs, IVs.
- **Format**: a tier and its banlist (`gen3ou`, `gen3ubers`, ...).
- **True battle**: the battle hoenn actually runs, with nothing hidden;
  what the players' logs and requests are made from. Not "de facto
  battle".
- **Consistent with the history**: not ruled out by anything the player
  has seen so far. Not "realizable" or "commensurate with".

## hoenn

- **Battle**: hoenn's full state, with everything known.
- **Durations**: hoenn's hidden counters (sleep, confusion, Encore,
  Disable, ...) as ranges a player could know. `randomize_hidden`
  resamples them.
- **Chance**: hoenn's record of every random draw in an update; tests use
  it to get the truth.

## The model

- **Public information** / **private information**: the public history
  (the spectator's log); a player's private history plus the public one.
- **Model** / **tracker**: a map from one player's private information to
  the model's state: the public state (a template hoenn `Battle` +
  `Durations`) and what the history rules out about the hidden sets. The
  tracker is the code that feeds it messages.
- **1-player** / **2-player model**: one player's model at test time (split
  log + request); both players' models in self-play, the public part
  computed once, from the omniscient log and hoenn.
- **`Info` prefix** (`InfoPokemon`, `InfoBattle`): the model's types.
  Not `Obs`, because the agent's per-decision input, the (log, request)
  pair, is what we call the observation.
- **Coarse** / **fine**: two 1-player models that differ only in their stat model.
  Coarse keeps stats as intervals (features, rollouts); fine keeps the
  exact set of t per stat and can count and sample spreads (sharper
  worlds, for tree search).
- **Domain**: the values a discrete field can still take, as an array
  of `bool` indexed by a hoenn enum. True = can be, false = can't be;
  **must be** is a **singleton** domain, not a flag. Evidence only clears
  values.
- **Item class**: items that act on a stat the same way, folded into one
  value of a stat key (`StatKey`). The item domain itself keeps every item.
- **t**: a stat's IV + EV points (0-94). A stat depends on its IV and EVs
  only through t, so the stat model keeps sets of t, not IV patterns.
- **Restriction**: giving the stat model the current item, ability and
  nature domains. It clears any value under which no spread fits the stat
  evidence; a cleared value restricts it again, until nothing changes. The only
  link between the domains and the stat model.
- **Joint constraint**: a fact about two fields together ("Choice Band
  only with Swarm"). Domains don't hold them; the model answers them when
  restricted to fields already chosen.
- **Sound**: the truth never leaves the model's sets. Every model must be
  sound; the coarse model's sets contain the fine model's.
- **Retroactive evidence**: a later message sharpens what an earlier one
  implied. Example: the foe's Houndoom falls asleep while it could be
  Early Bird or Flash Fire, so its wake-up turn is wide; Flash Fire
  activating later narrows that past range. Kept by storing evidence that
  doesn't depend on the unknown (sleep attempts, not a wake-up turn).
- **Prior**: weights over what the model allows (spent EVs, standard
  IVs, usage). It weights samples and never removes a world from the
  model's sets.
- **Out of model**: some domain is empty, so something the model doesn't
  cover happened, or there's a bug.

## The network and search

- **Turn embedding**: one vector per turn, pooled from that turn's
  message tokens, fed to a sequence model over turns. Not "summary
  token".
- **Engineered features**: network inputs computed from the model (stat
  bands, item candidates, HP bounds). Not "auxiliary inputs".
- **What the foe knows about us**: the foe's half of a 2-player model in a
  training game, used as features and as prediction targets.
- **Belief net**: samples a set field by field; each field is masked to
  the domain the model gives it, given the fields already sampled.
- **Determinization**: one sampled world consistent with the player's
  history: a hoenn `Battle` + `Durations` that passes `valid()`.
- **Rollout** (in search): from one determinization, play each legal
  choice a few turns with the policy and score the leaf with the value
  net; Q is the mean over worlds. After Ataraxos. Say "search rollout"
  when it could be confused with collecting training games.

## Names

- **hoenn**: the Gen III engine. **Birch**: this suite of tools (an
  earlier Birch was a driver on ADV-Simulator). **oak** / **safari**: the Gen 1 engine and
  its Python client and tracker. **Metamon**: an offline-RL Showdown
  agent. **Ataraxos**: the Stratego agent whose training and search we
  follow.

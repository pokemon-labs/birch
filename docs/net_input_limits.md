# Net input: known gaps and limits

Notes from reading `src/tokens.hpp` (`encode`, the request), `src/state_tokens.hpp`
(`encode_state`), `python/nn/encoders.py` (`embed_request`) and `python/nn/causal.py`
(`embed_state`, `decide`) on 2026-11-12. These describe the input format, so they apply
to every `cs`-family net (cs, cs2, cs2b and the exploiters trained from them), not only
cs2b. Nothing here has been changed. Items marked *unverified* are guesses.

## 1. No PP for the bench (confirmed)

The request gives `pp` / `maxpp` only for the active Pokémon's 4 moves (Showdown's
`active[0].moves`). The 6 side entries carry move IDs only. The state tokens hold no
PP for our side either. So the net cannot see that a benched Pokémon's only answer (say,
a Sleep Talk or Recover user) is low or out of PP until it comes in. It could reconstruct
PP from the log, but only within the 32-update window.

Our own PP is exact from our log. Bookkeeping already counts PP (CLAUDE.md: "PP and sleep
counts as bounds"). Whether that count covers our own side has not been checked.

## 2. A bench Pokémon is one summed vector

`embed_request` builds each side slot as
`species + gender + status + Σ move(4) + ability + item + Linear(scalars)`. The switch
key for `swap(s)` is that slot's token after the decision transformer. Nothing in the
input gives:

- move types, power or category; the net learns them only through the move embedding;
- type effectiveness or immunity of our bench moves against the foe's active (types are
  in the foe's active state token, and Levitate follows from the species when it's the
  only ability);
- which of the 4 moves a fact belongs to: the moves are a bag summed in with everything
  else.

To answer "does Metagross have anything that touches Gengar?", the net has to pull that
out of a sum of 8 embeddings and match it against the foe token by attention. That is
learnable in principle, but nothing makes it easy.

**The Metagross-into-Gengar switch** (2026-11-12): this is a plausible cause, not a
confirmed one. Metagross resists Ghost in Gen III, so as a defensive switch into Shadow
Ball it is reasonable, even with no way to hit back. We need the replay and Metagross's
set to tell a resist-switch from a blind spot. A candidate feature that uses only public
information: per (our slot, foe active), the best effectiveness × power among that slot's
moves, along with the immunities the foe is known to have.

## 3. Foe items and abilities age out after 32 updates

The state tokens' foe slots hold exists, seen, species, level, HP, status and seen moves.
They hold **no revealed item or ability**, no Knock Off/Trick state, and no PP used. A
Leftovers, Choice Band or ability that was revealed is visible only in log lines. Once the
reveal falls outside the causal `window` (32 summaries), the net loses it. The same applies
to our side's public info, i.e. what the foe has seen of us.

## 4. Smaller things

- Return and Frustration power (`power[4]`, side fields 16-19) are encoded but never read
  by `embed_request`.
- `status` is embedded by its raw byte (`& 0xFF`), so each sleep or toxic counter value
  gets its own embedding row instead of status + counter. *Unverified* whether hoenn packs
  the counter into those bits.
- The header goes through `clamp(0, 8)` and a Linear on raw ints, so `kind` (0-2) is
  treated as a magnitude. It is minor because `request_kind` also embeds it.
- Stats are divided by a fixed 512. Shuckle's Def goes over 1 at that scale. That's
  harmless but uneven.
- The foe's moves are only the ones seen, with no "might have" mass. The model's `MoveObs`
  (can't, might, has) is not wired into the net.

## Plan

The user's plan (2026-11-12): the coarse model will eventually supply static, per-decision
inputs that don't forget. Revealed items and abilities, seen moves, PP, and stat bounds come
from the model's state, not from the 32-update log window. That covers item 3 and the foe
half of the "might have" gap. Our bench PP (item 1) is ours to know exactly, from Bookkeeping
or the model.

Still open: whether these inputs come from the coarse model or the 2-player model
(CLAUDE.md, open choice 2); whether matchup features (item 2) are among them; and how the
inputs change the checkpoints' shapes (a new net, or zero-initialized new columns loaded
from cs2b by name).

# To fix later: switch retried under a hidden trap

Noted 2026-11-08. Known behaviour, not patched yet (the user's call).

## What happens

When the foe's species could have a trapping ability (Arena Trap, Magnet
Pull), Showdown's request says `maybeTrapped`, not `trapped`. If we pick a
switch and the trap is real, Showdown answers `|error|[Unavailable choice]
Can't switch: The active Pokémon is trapped` and sends an `update`
re-request with `trapped` (`src/request_data.hpp:19-34`;
`src/battle_data.hpp:170-175` emulates this in training).

That `trapped` holds for that re-request only. Next turn's request says
`maybeTrapped` again, so the bot can pick the switch again, get the same
error, and repeat, every turn the same foe stays in. On the ladder
(2026-11-07, birch's brew) there were about 57 such errors in `bot.log`, 8 of
them in one 291-decision loss.

## Why it is safe to remember

Going from `maybeTrapped` to `trapped` means the foe's active really has the
ability. While that foe stays in, and our active is still one it traps, we
stay trapped.

## Fix (sketch, not decided)

- Remember "this foe traps us" after the error, keyed on (our active, foe
  active). Our side is part of the key because Arena Trap and Magnet Pull
  depend on our Pokémon (Flying, Levitate, Steel type).
- Clear it when either Pokémon leaves the field (switch, faint, Baton Pass,
  Roar/Whirlwind).
- While it's set, treat `maybeTrapped` as `trapped`: mask the switches.
- Open: do this only in the bot client, or also in `battle_data.hpp` so
  training sees the same requests? Changing training changes what the
  `trapped` / `maybe_trapped` tokens (`src/tokens.hpp:330`) mean, which
  current nets were trained on.
- Better still: the foe's ability is now known, so the 1-player model's
  `AbilityObs` could hold it and drive the mask.

## Check with temporary tests

Write throwaway tests, run them, then delete them (or keep one if it turns
out useful):

1. Arena Trap Dugtrio against a grounded non-Flying foe. We pick a switch:
   expect the error, `update`, then `trapped`.
2. Next turn, same two actives: the request says `maybeTrapped`. With the
   fix, the switch is masked. Without it, the switch is offered again
   (shows the bug).
3. Our active switches out, or Dugtrio leaves: the memory clears, and the
   switch is offered again.
4. Not trapped: a Flying or Levitate Pokémon facing Arena Trap, and a
   non-Steel Pokémon facing Magnet Pull. One `maybeTrapped` switch succeeds
   and nothing is remembered.
5. Replay a ladder log with the errors (`~/brew/games/` on the box, e.g.
   `battle-gen3ou-2710703784-*`) through the client. After the first error
   against that foe, no more trapped errors.

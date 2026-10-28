# Player agent: design considerations

2026-10-26. Planning only; nothing decided about the implementation.

## Purpose

The agent is the player and the conversation partner, with a real
understanding of Gen 3 singles that it builds itself. Everything else is a
tool it calls:

- the trained net's policy and value;
- the bookkeeping (always available);
- later, the belief model and search;
- tools it writes for itself as it sees fit, such as a damage calc.

All of it runs on rented compute.

## The loop

One battle at a time, one Player subagent per battle (Opus 5.5, effort
medium).

1. The main agent waits for a game, then spawns the Player with the Player
   context.
2. The Player plays the game out, managing its own clock.
3. The Player analyzes the game.
4. The Player updates its context, memories, data and tools in the player
   dir.
5. The Player returns; the main agent waits for the next game.

## Modes

| Mode | What it gives | Concerns |
| --- | --- | --- |
| Ladder, working while it waits | Real opponents | Bot matches are off by default, so games are rare; whether Showdown allows ladder search from a datacenter address is unchecked; "work while waiting" needs defining |
| Against the raw net or search | Games on demand; after the game, the full log with both teams | The opponent is a fixed style of play |
| Against another agent | A thinking opponent | Two agents per game, double the cost; neither may see the other's live state; their writes to a shared player dir collide |

## Learning

This is the hard part. The agent starts tabula rasa: no Smogon or other
loaded strategy, only the rules, its tools and an empty player dir.

- **Tabula rasa is about loaded context, not the model.** Opus already
  knows a lot of Gen 3 OU from pretraining. What it learns here should be
  checked against its own games, not taken on faith from memory.
- **Games are a weak signal.** Agent games are expensive, maybe dozens a
  day, and one result is mostly noise. Learning has to come from analyzing
  each game, not counting wins.
- **Per-turn predictions are a dense signal.** Each turn, the agent writes
  down what it expects: the foe's move or switch, a hidden item, a damage
  range. The log grades it. That gives feedback every turn and measures
  understanding directly.
- **Hindsight.** After a game against the net, the agent has the true
  teams. It can ask the net or search for the value of alternatives at key
  turns, and replay from a turn, so a lesson becomes something it can test.
- **Memory hygiene.** The risk is a pile of wrong or contradictory lessons.
  Each lesson cites its evidence (game, turn) and a confidence, and gets
  revisited. Consolidate periodically, and cap what gets loaded at game
  start.
- **Measurement.** A fixed set of positions with answers from search, rerun
  after each round of learning, is cheap. Occasional games against a fixed
  net checkpoint give a win rate with a confidence interval.
- **What success means.** The net will probably out-pick an LLM move for
  move. The agent's edge is understanding and explaining. Decide whether we
  measure understanding (the predictions) or winning.
- **Time management** is the agent's to learn, so it must be able to see
  the clock.

## Tools, repo and containment

- **Its own repo** (leaning this way over living inside birch). It survives
  the end of a rental and keeps a reviewable history of what the agent
  learned, one commit per game.
- **Knowing how to build on hoenn and birch.** This is the main cost of a
  separate repo. It needs a toolmaking guide: what exists in hoenn and
  birch, and how to build a tool against pinned versions of both.
- **Containment.** The Player writes only inside its own repo, reads hoenn
  and birch, and reaches the bot only for its own battle. There are several
  ways to enforce that; not chosen yet.

## Open questions

- What we measure: understanding (prediction accuracy), winning, or both?
- Does tabula rasa also rule out mechanics notes, leaving only the engine
  as a tool?
- What the Player does while waiting on the ladder.
- Against another agent: a shared player dir or one each, and how their
  lessons merge.
- How containment is enforced.
- How the main agent runs on the box, and whether your plan's usage covers
  a subagent per game.
- Chat with opponents: waiting on Showdown staff.

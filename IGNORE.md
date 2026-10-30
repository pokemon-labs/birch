# now

~~Use remaining box time to run test with crappy search vs raw~~

Teambuilding in OU is probably paused for the time being. I think I would rather do it in Smogon 1v1 first 

Are all programs python scripts? That answer should dictate how this repo is organized

Sort nn/ out, group arch specific modules into folders and keep common stuff in nn/, move nn/ into src/

Move nn/ tests into main tests dir. Rename tools/ to tests/ ?

~~Remove D network infra?~~

~~Needs cmake build system~~

~~use latest hoenn commit not pinned for tests that pull~~

~~No 'using namespace'. First add hoenn:: back to everything then later user will review if its excessive~~

~~Update CI with new tests~~

Renames
    - BattleData to ServerBattle?


Can we speed up Self Play by applying log/request info directly to tensors without intermediate structs. Is this fruitful?

Format and Assumption enums should be used for teambuilder, move out of model into src/ proper
    This also include teambuilder.hpp, which I think tells us whats still allowed given Competitive assumption
    Should assumptions assert what levels are possible in determinization and building? Probably?

Finish CoarseStats!!!

Can we write tests to ensure that showdown data is currect (Teambuilder hints, OU format rules bans etc)


# Search

Get search working before doing any 'later'

# later

Test CS2b with:
    - Replicator Dynamics update rule
    - perturbed teams (all iteams/move/etc), undersized teams,
    - even longer games/iter
    - same games/iter but change minibatch size (smaller worse? Idk)

Try distilling current net

Input Encoding: Set deduction tokens + (move/switch/pass/uknown histories?)
    If we decode action tokens with opp set tokens do we get better inference if we boostrap the start of the game with latest sets?

Stall lord fine tuning
    Remove turn cap

Come up with ideas for PP management, long term thinking (How do I kill suicune)
    Maybe attend each revealed opp mon with our bench to think about what we need to KO that mon

# 1v1

All species levels etc?
    Assume lvl 100. 

Pick species first? This makes it easy to encode the team preview observations as opp's private history since any rollout after those three are set will be valid

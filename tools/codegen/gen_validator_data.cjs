#!/usr/bin/env node
// Writes src/model/validator_data.hpp: the data Showdown's team validator
// reads in gen 3, for the C++ port in src/model/validator.hpp. From the
// validator's own dex (Dex.forFormat('gen3ou'), the gen3 mod):
//
// - species: every gen 1-3 species, plus the gen 4 ones they point at
//   (Munchlax as Snorlax's prevo, Rhyperior as Rhydon's evo), with the fields
//   the validator reads;
// - learnsets: per species, each move's gen 3 sources (later gens are
//   skipped by the validator in gen 3, and no species has gen 1-2 ones);
//   the chain getFullLearnset walks; and, for mothers, every move with any
//   source (motherCanLearn);
// - events: eventData per species (generation only for events after gen 3,
//   which fail on it first);
// - per format: the species, items, abilities and moves its rule table bans,
//   its combination bans, and which hooked rules it has.
//
//   node tools/codegen/gen_validator_data.cjs [--showdown PATH] > src/model/validator_data.hpp
//
// Default PATH: ~/hoenn/showdown, the server hoenn's tests pin
// (tools/criteria.toml there). hoenn's IDs come from its src/data/names.hpp.
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');

const hoenn = path.join(os.homedir(), 'hoenn');
let showdown = path.join(hoenn, 'showdown');
const args = process.argv.slice(2);
if (args[0] === '--showdown' && args[1]) showdown = args[1];
const {Dex, toID} = require(path.join(showdown, 'dist/sim'));
const {TeamValidator} = require(path.join(showdown, 'dist/sim/team-validator'));

// The formats in birch's Format enum that have a Showdown rule table.
const FORMATS = {OU: 'gen3ou'};

const names = fs.readFileSync(path.join(hoenn, 'src/data/names.hpp'), 'utf8');
function ids(array) {
  const m = names.match(new RegExp(array + '\\[[A-Z0-9]+\\] = \\{([\\s\\S]*?)\\n\\};'));
  if (!m) throw new Error(`no ${array} in names.hpp`);
  return [...m[1].matchAll(/"([^"]*)"/g)].map(x => x[1]);
}
const enumNames = (file, e) => fs.readFileSync(path.join(hoenn, 'src/data', file), 'utf8')
  .match(new RegExp(`enum class ${e} : \\w+ \\{([\\s\\S]*?)\\n\\};`))[1]
  .split('\n').map(s => s.trim().replace(/,.*$/, '')).filter(s => /^[A-Z]/.test(s));
const SPECIES = enumNames('species.hpp', 'Species');
const MOVES = enumNames('moves.hpp', 'Move');
const ABILITIES = enumNames('abilities.hpp', 'Ability');
const ITEMS = enumNames('items.hpp', 'Item');
const NATURES = enumNames('natures.hpp', 'Nature');
const TYPES = enumNames('types.hpp', 'Type');
const speciesIds = ids('SPECIES_IDS');
const moveIds = ids('MOVE_IDS');
const abilityIds = ids('ABILITY_IDS');
const itemNames = [...names.match(/ITEM_IDS\[\d+\] = \{([\s\S]*?)\n\};/)[1]
  .matchAll(/\{"([^"]*)", Item::(\w+)\}/g)].map(x => [x[1], x[2]]);

// Where the decomp's name isn't Showdown's.
const MOVE_ALIASES = {
  smellingsalt: 'smellingsalts', faintattack: 'feintattack',
  hijumpkick: 'highjumpkick', vicegrip: 'visegrip',
};

const validator = TeamValidator.get(FORMATS.OU);
const dex = validator.dex;

// Showdown ID -> hoenn enum name.
const moveEnum = {};
moveIds.forEach((id, i) => { if (id) moveEnum[MOVE_ALIASES[id] || id] = MOVES[i]; });
const abilityEnum = {};
abilityIds.forEach((id, i) => { if (id) abilityEnum[id] = ABILITIES[i]; });
const speciesEnum = {};
speciesIds.forEach((id, i) => { if (id) speciesEnum[id] = SPECIES[i]; });
const hoennMove = id => {
  if (!(id in moveEnum)) throw new Error(`no hoenn move for ${id}`);
  return `Move::${moveEnum[id]}`;
};
const hoennAbility = name => {
  const id = toID(name);
  if (!(id in abilityEnum)) throw new Error(`no hoenn ability for ${id}`);
  return `Ability::${abilityEnum[id]}`;
};

// The species table: gen 1-3, then whatever they reference, by BFS.
const sd = [];
const sdIndex = {};
function addSpecies(id) {
  id = toID(id);
  if (!id || id in sdIndex) return;
  const s = dex.species.get(id);
  if (!s.exists) throw new Error(`no species ${id}`);
  sdIndex[id] = sd.length;
  sd.push(s);
}
for (const s of dex.species.all()) {
  if (s.gen <= 3 && !s.isNonstandard) addSpecies(s.id);
}
const NATIVE = sd.length;
for (let i = 0; i < sd.length; i++) {
  const s = sd[i];
  addSpecies(s.prevo);
  for (const e of s.evos) addSpecies(e);
  addSpecies(s.mother);
  addSpecies(s.baseSpecies);
  addSpecies(s.changesFrom);
  for (const {species} of dex.species.getFullLearnset(s.id)) addSpecies(species.id);
}
const idx = id => (id && toID(id) in sdIndex) ? sdIndex[toID(id)] : -1;

const EGG_GROUPS = [...new Set(sd.flatMap(s => s.eggGroups))].sort();
const eggMask = s => s.eggGroups.reduce((m, g) => m | (1 << EGG_GROUPS.indexOf(g)), 0);
if (EGG_GROUPS.length > 16) throw new Error('too many egg groups');

// Gen 3 learnsets. Kinds: L (arg = level), M, T, E, S (arg = event index), R;
// N marks a move Smeargle has with no gen 3 source (`sources.length` matters
// to Sketch).
const learn = [];
const learnRange = [];
for (const s of sd) {
  const begin = learn.length;
  const ls = dex.species.getLearnsetData(s.id).learnset;
  if (ls) {
    const rows = [];
    for (const moveid of Object.keys(ls)) {
      if (!(moveid in moveEnum)) {
        if (ls[moveid].some(src => src[0] === '3')) throw new Error(`gen 3 source for ${moveid}`);
        continue;
      }
      let any = false;
      for (const src of ls[moveid]) {
        if (src[0] !== '3') {
          if (+src[0] < 3) throw new Error(`gen ${src[0]} source in gen 3: ${s.id} ${moveid}`);
          continue;
        }
        any = true;
        const kind = src[1];
        if (!'LMTESR'.includes(kind)) throw new Error(`source ${src}`);
        const arg = kind === 'L' || kind === 'S' ? +src.slice(2) : 0;
        rows.push([moveid, kind, arg]);
      }
      if (!any && ls.sketch) rows.push([moveid, 'N', 0]);
    }
    // Sorted by move for lookup, sources kept in Showdown's order per move.
    const order = Object.fromEntries(Object.keys(moveEnum).map(id => [id, MOVES.indexOf(moveEnum[id])]));
    rows.sort((a, b) => order[a[0]] - order[b[0]]);
    learn.push(...rows);
  }
  learnRange.push([begin, learn.length]);
}

// Mothers: every move in their full learnset, any gen.
const motherMoves = {};
for (const s of sd) {
  if (!s.mother) continue;
  const m = toID(s.mother);
  if (m in motherMoves) continue;
  const set = new Set();
  for (const {learnset} of dex.species.getFullLearnset(m)) {
    for (const moveid in learnset) if (moveid in moveEnum) set.add(moveid);
  }
  motherMoves[m] = [...set];
}

// getFullLearnset chains.
const chains = [];
const chainRange = [];
for (const s of sd) {
  const begin = chains.length;
  if (s.gen <= 3 && !s.isNonstandard) {
    for (const {species} of dex.species.getFullLearnset(s.id)) chains.push(idx(species.id));
  }
  chainRange.push([begin, chains.length]);
}

// Events.
const STATS = ['hp', 'atk', 'def', 'spe', 'spa', 'spd']; // hoenn's Stats order
const events = [];
const eventRange = [];
for (const s of sd) {
  const begin = events.length;
  const data = dex.species.getLearnsetData(s.id).eventData || [];
  for (const e of data) {
    const known = ['generation', 'level', 'moves', 'pokeball', 'gender', 'nature', 'shiny', 'ivs',
      'isHidden', 'abilities', 'perfectIVs', 'source', 'emeraldEventEgg', 'from'];
    for (const k of Object.keys(e)) if (!known.includes(k)) throw new Error(`event field ${k}`);
    if (e.generation > 3) {
      events.push({generation: e.generation});
      continue;
    }
    if (e.abilities && e.abilities.length > 1) throw new Error('several event abilities');
    events.push({
      generation: e.generation,
      level: e.level || 0,
      shiny: e.shiny === true ? 2 : e.shiny ? 1 : 0,
      gender: e.gender === 'M' ? 'Gender::Male' : e.gender === 'F' ? 'Gender::Female' : 'Gender::None',
      nature: e.nature ? NATURES.indexOf(e.nature) : -1,
      ivs: e.ivs ? STATS.map(k => k in e.ivs ? e.ivs[k] : -1) : null,
      perfectIVs: e.perfectIVs || 0,
      ability: e.abilities ? hoennAbility(e.abilities[0]) : 'Ability::None',
      nAbilities: e.abilities ? e.abilities.length : 0,
      isHidden: !!e.isHidden,
      emerald: !!e.emeraldEventEgg,
    });
  }
  eventRange.push([begin, events.length]);
}

// Hidden Power IVs per type (TypeInfo.HPivs, the rest 31).
const hpIvs = TYPES.map(t => {
  const type = dex.types.get(t);
  if (!type.exists || !type.HPivs || t === 'Normal') return null;
  return STATS.map(k => k in type.HPivs ? type.HPivs[k] : 31);
});

// Moves the clauses look at.
const ohko = Object.keys(moveEnum).filter(id => dex.moves.get(id).ohko);
const accuracyDrop = Object.keys(moveEnum).filter(id => {
  const m = dex.moves.get(id);
  if (m.boosts?.accuracy) return m.boosts.accuracy < 0;
  return m.secondaries?.some(x => x.chance === 100 && x.boosts?.accuracy && x.boosts.accuracy < 0);
});
const noSketch = Object.keys(moveEnum).filter(id => dex.moves.get(id).flags.nosketch);

// Per format.
function formatRules(key, id) {
  const v = TeamValidator.get(id);
  const rt = v.ruleTable;
  const set = {name: 'x', species: 'Bulbasaur', moves: []};
  const bannedSpecies = SPECIES.map((n, i) => {
    if (!i) return true;
    const s = v.dex.species.get(speciesIds[i]);
    return v.checkSpecies(set, s, s, {}) !== null;
  });
  const bannedItems = ITEMS.map(n => {
    const members = n === 'None' ? [''] : itemNames.filter(([, e]) => e === n).map(([i]) => i);
    // Legal if some Showdown item it stands for is.
    return !members.some(i => {
      const item = v.dex.items.get(i);
      if (i && !item.exists) return false;
      return v.checkItem(set, item, {}) === null;
    });
  });
  const bannedAbilities = ABILITIES.map((n, i) => {
    if (!i) return true;
    const a = v.dex.abilities.get(abilityIds[i]);
    return !a.exists || v.checkAbility(set, a, {}) !== null;
  });
  const bannedMoves = MOVES.map((n, i) => {
    if (!i) return true;
    const id = n.startsWith('HiddenPower') ? 'hiddenpower' : MOVE_ALIASES[moveIds[i]] || moveIds[i];
    const m = v.dex.moves.get(id);
    return !m.exists || v.checkMove(set, m, {}) !== null;
  });
  // Combination bans whose atoms all exist in hoenn; the others can't match.
  const atom = a => {
    const [kind, val] = a.split(':');
    if (kind === 'pokemon') return speciesEnum[val] ? `{Atom::Species, uint16_t(Species::${speciesEnum[val]})}` : null;
    if (kind === 'move') return moveEnum[val] ? `{Atom::Move, uint16_t(Move::${moveEnum[val]})}` : null;
    if (kind === 'ability') return abilityEnum[val] ? `{Atom::Ability, uint16_t(Ability::${abilityEnum[val]})}` : null;
    if (kind === 'item') {
      const e = itemNames.find(([i]) => i === val);
      if (!e) return null;
      if (['Other', 'Mail'].includes(e[1])) throw new Error(`ban on ${val}, which hoenn folds into ${e[1]}`);
      return `{Atom::Item, uint16_t(Item::${e[1]})}`;
    }
    throw new Error(`ban atom ${a}`);
  };
  // An array before Showdown c0845f3, a Map by rule ID since.
  const bans = list => [...(Array.isArray(list) ? list : list.values())].map(([rule, , limit, atoms]) => {
    const a = atoms.map(atom);
    return a.includes(null) ? null : {rule, limit, atoms: a};
  }).filter(Boolean);
  const hooked = new Set();
  for (const [r] of rt) {
    if ('!+-*'.includes(r[0])) continue;
    const s = v.dex.formats.get(r);
    if (s.onValidateSet || s.onValidateTeam || s.onChangeSet || s.checkCanLearn) hooked.add(r);
  }
  const KNOWN = ['obtainable', 'obtainablemisc', 'speciesclause', 'nicknameclause', 'ohkoclause',
    'accuracytrapclause', 'oneboostpasserclause', 'speedpassclause'];
  for (const r of hooked) if (!KNOWN.includes(r)) throw new Error(`${id}: rule ${r} isn't ported`);
  if (v.format.validateSet || v.format.onValidateSet || v.format.validateTeam ||
      v.format.onValidateTeam || v.format.onChangeSet) throw new Error(`${id} has its own hooks`);
  return {
    key, bannedSpecies, bannedItems, bannedAbilities, bannedMoves,
    complex: bans(rt.complexBans), complexTeam: bans(rt.complexTeamBans),
    flags: {
      obtainable_moves: rt.has('obtainablemoves'),
      obtainable_abilities: rt.has('obtainableabilities'),
      obtainable_misc: rt.has('obtainablemisc'),
      nonexistent_banned: rt.isBanned('nonexistent'),
      species_clause: rt.has('speciesclause'),
      ohko_clause: rt.has('ohkoclause'),
      accuracy_trap_clause: rt.has('accuracytrapclause'),
      one_boost_passer_clause: rt.has('oneboostpasserclause'),
      speed_pass_clause: rt.has('speedpassclause'),
    },
    evLimit: rt.evLimit, maxMoveCount: rt.maxMoveCount, minLevel: rt.minLevel, maxLevel: rt.maxLevel,
    defaultLevel: rt.defaultLevel, minTeamSize: rt.minTeamSize, maxTeamSize: rt.maxTeamSize,
    minSourceGen: rt.minSourceGen,
  };
}
const formats = Object.entries(FORMATS).map(([k, id]) => formatRules(k, id));
for (const f of formats) {
  if (f.evLimit === null || f.minSourceGen !== 1 || f.maxLevel !== 100 || f.defaultLevel !== 100 ||
      f.minLevel !== 1 || validator.ruleTable.adjustLevel) {
    throw new Error(`${f.key}: limits the port assumes don't hold`);
  }
}
// The port assumes these hold in gen 3 (see validator.hpp).
for (const s of sd.slice(0, NATIVE)) {
  if (dex.species.eggMovesOnly(s, s)) throw new Error(`${s.id}: eggMovesOnly`);
  if (s.abilities.H) throw new Error(`${s.id} has a hidden ability`);
}

// Output.
const out = [];
const w = s => out.push(s);
const sp = i => (i < 0 ? -1 : i);
w(`// Code generated by \`tools/codegen/gen_validator_data.cjs\` from Showdown's gen 3 dex - manual
// edits will be overwritten.

#pragma once

#include <cstdint>

#include "data.hpp"
#include "formats.hpp"

namespace birch::vdata {

using hoenn::Ability;
using hoenn::Gender;
using hoenn::Move;
using hoenn::Species;

// Egg groups, as bits: ${EGG_GROUPS.join(', ')}.
inline constexpr uint16_t EGG_UNDISCOVERED = ${1 << EGG_GROUPS.indexOf('Undiscovered')};
inline constexpr uint16_t EGG_FIELD = ${1 << EGG_GROUPS.indexOf('Field')};

// A species as the validator sees it. Indices are into SPECIES_TABLE (-1:
// none). gender: 'M', 'F', 'N' or 0 (both).
struct SpeciesInfo {
  Species hoenn;   // None for the gen 4 species referenced
  uint8_t gen;
  char gender;
  uint16_t egg_groups;
  bool can_hatch;
  bool has_learnset;
  bool event_only;
  bool forme;      // a forme of base (Deoxys-Attack)
  bool smeargle;
  int16_t prevo, evo, base, mother, changes_from;
  uint8_t evos;
  uint8_t evo_level;
  uint16_t num;
  Ability abilities[2];
  uint32_t learn_begin, learn_end;
  uint16_t chain_begin, chain_end;
  uint16_t event_begin, event_end;
  int16_t mother_moves; // index into MOTHER_MOVES, or -1
  bool level_move_evo;  // evoType levelMove (Mr. Mime, Sudowoodo)
  Move evo_move;
};

enum class Source : uint8_t { L, M, T, E, S, R, N };

struct LearnEntry {
  Move move;
  Source kind;
  uint8_t arg; // level for L, event index for S
};

// shiny: 0 must not be, 1 either, 2 must be. ivs in Stats order, -1 unset.
struct EventInfo {
  uint8_t generation;
  uint8_t level;
  uint8_t shiny;
  Gender gender;
  int8_t nature;
  bool has_ivs;
  int8_t ivs[6];
  uint8_t perfect_ivs;
  uint8_t n_abilities;
  Ability ability;
  bool is_hidden;
  bool emerald_event_egg;
};
`);
w(`inline constexpr uint16_t NATIVE_SPECIES = ${NATIVE};`);
w(`inline constexpr uint16_t N_SPECIES = ${sd.length};`);
w(`inline constexpr SpeciesInfo SPECIES_TABLE[N_SPECIES] = {`);
const motherList = Object.keys(motherMoves);
sd.forEach((s, i) => {
  const h = speciesEnum[s.id];
  if (i < NATIVE && !h && !s.battleOnly) throw new Error(`${s.id} isn't in hoenn`);
  const native = i < NATIVE;
  const ab = [s.abilities[0], s.abilities[1]].map(a => a && native ? hoennAbility(a) : 'Ability::None');
  const g = s.gender ? `'${s.gender}'` : '0';
  w(`    {Species::${h || 'None'}, ${s.gen}, ${g}, ${eggMask(s)}, ${s.canHatch}, ` +
    `${!!dex.species.getLearnsetData(s.id).learnset}, ${!!dex.species.getLearnsetData(s.id).eventOnly}, ` +
    `${!!s.forme}, ${s.id === 'smeargle'}, ${sp(idx(s.prevo))}, ${sp(idx(s.evos[0]))}, ${sp(idx(s.baseSpecies))}, ` +
    `${sp(idx(s.mother))}, ${sp(idx(s.changesFrom))}, ${s.evos.length}, ${s.evoLevel || 0}, ${s.num}, ` +
    `{${ab.join(', ')}}, ${learnRange[i][0]}, ${learnRange[i][1]}, ${chainRange[i][0]}, ${chainRange[i][1]}, ` +
    `${eventRange[i][0]}, ${eventRange[i][1]}, ${s.mother ? motherList.indexOf(toID(s.mother)) : -1}, ` +
    `${s.evoType === 'levelMove'}, ${s.evoMove && native ? hoennMove(toID(s.evoMove)) : 'Move::None'}}, // ${s.id}`);
});
w(`};\n`);
w(`// hoenn Species -> SPECIES_TABLE index.`);
w(`inline constexpr int16_t FROM_HOENN[hoenn::SPECIES] = {${SPECIES.map((n, i) => i ? idx(speciesIds[i]) : -1).join(', ')}};\n`);
w(`inline constexpr LearnEntry LEARN[${Math.max(learn.length, 1)}] = {`);
for (const [m, k, a] of learn) w(`    {${hoennMove(m)}, Source::${k}, ${a}},`);
w(`};\n`);
w(`inline constexpr int16_t CHAINS[${Math.max(chains.length, 1)}] = {${chains.join(', ')}};\n`);
w(`inline constexpr EventInfo EVENTS[${Math.max(events.length, 1)}] = {`);
for (const e of events) {
  if (e.level === undefined) { w(`    {${e.generation}, 0, 0, Gender::None, -1, false, {}, 0, 0, Ability::None, false, false},`); continue; }
  w(`    {${e.generation}, ${e.level}, ${e.shiny}, ${e.gender}, ${e.nature}, ${!!e.ivs}, ` +
    `{${(e.ivs || [-1, -1, -1, -1, -1, -1]).join(', ')}}, ${e.perfectIVs}, ${e.nAbilities}, ${e.ability}, ` +
    `${e.isHidden}, ${e.emerald}},`);
}
w(`};\n`);
w(`// Every move in a mother's full learnset (motherCanLearn), sorted.`);
w(`inline constexpr Move MOTHER_MOVES[${motherList.length}][${Math.max(...Object.values(motherMoves).map(x => x.length)) + 1}] = {`);
for (const m of motherList) {
  const ms = motherMoves[m].map(id => MOVES.indexOf(moveEnum[id])).sort((a, b) => a - b).map(i => `Move::${MOVES[i]}`);
  w(`    {${ms.join(', ')}}, // ${m}`);
}
w(`};\n`);
w(`// Fathers are tried in dex order (the blacklist they share makes it matter).`);
w(`inline constexpr uint16_t N_FATHER_ORDER = ${NATIVE};\n`);
w(`// TypeInfo.HPivs, in Stats order; all -1 for types Hidden Power can't be.`);
w(`inline constexpr int8_t HP_IVS[hoenn::TYPES][6] = {`);
for (let t = 0; t < TYPES.length; t++) w(`    {${(hpIvs[t] || [-1, -1, -1, -1, -1, -1]).join(', ')}}, // ${TYPES[t]}`);
w(`};\n`);
const moveList = (name, list) => w(`inline constexpr Move ${name}[] = {${list.map(hoennMove).join(', ')}};`);
moveList('OHKO_MOVES', ohko);
moveList('ACCURACY_DROP_MOVES', accuracyDrop);
moveList('NO_SKETCH_MOVES', noSketch);
w(``);
w(`enum class Atom : uint8_t { Species, Move, Item, Ability };
struct BanAtom {
  Atom kind;
  uint16_t value;
};
struct ComplexBan {
  uint8_t limit; // 0: the whole combination is banned
  uint8_t n;
  BanAtom atoms[4];
};

struct FormatRules {
  bool banned_species[hoenn::SPECIES];
  bool banned_items[hoenn::ITEMS];
  bool banned_abilities[hoenn::ABILITIES];
  bool banned_moves[hoenn::MOVES];
  uint8_t n_complex, n_complex_team;
  ComplexBan complex[8];
  ComplexBan complex_team[8];
  bool obtainable_moves, obtainable_abilities, obtainable_misc, nonexistent_banned;
  bool species_clause, ohko_clause, accuracy_trap_clause, one_boost_passer_clause, speed_pass_clause;
  uint16_t ev_limit;
  uint8_t max_move_count, min_level, max_level, min_team_size, max_team_size;
};
`);
const bools = a => `{${a.map(b => (b ? 1 : 0)).join(', ')}}`;
const banList = l => `{${l.map(b => `{${b.limit}, ${b.atoms.length}, {${b.atoms.join(', ')}}}`).join(', ')}}`;
for (const f of formats) {
  if (f.complex.length > 8 || f.complexTeam.length > 8) throw new Error('too many bans');
  w(`inline constexpr FormatRules RULES_${f.key} = {`);
  w(`    ${bools(f.bannedSpecies)},`);
  w(`    ${bools(f.bannedItems)},`);
  w(`    ${bools(f.bannedAbilities)},`);
  w(`    ${bools(f.bannedMoves)},`);
  w(`    ${f.complex.length}, ${f.complexTeam.length}, ${banList(f.complex)}, ${banList(f.complexTeam)},`);
  const fl = f.flags;
  w(`    ${fl.obtainable_moves}, ${fl.obtainable_abilities}, ${fl.obtainable_misc}, ${fl.nonexistent_banned},`);
  w(`    ${fl.species_clause}, ${fl.ohko_clause}, ${fl.accuracy_trap_clause}, ${fl.one_boost_passer_clause}, ${fl.speed_pass_clause},`);
  w(`    ${f.evLimit}, ${f.maxMoveCount}, ${f.minLevel}, ${f.maxLevel}, ${f.minTeamSize}, ${f.maxTeamSize},`);
  w(`};`);
  for (const b of f.complex.concat(f.complexTeam)) w(`// ${f.key}: ${b.rule}`);
}
w(`
// The rule table for a format with one, or nullptr (Hackmons, Custom).
constexpr const FormatRules* rules(Format format) {
  switch (format) {
${formats.map(f => `  case Format::${f.key}: return &RULES_${f.key};`).join('\n')}
  default: return nullptr;
  }
}

} // namespace birch::vdata
`);
process.stdout.write(out.join('\n'));

#!/usr/bin/env node
// Random gen 3 sets and teams with Showdown's verdicts, for check_validator
// (which runs the C++ port on them and compares). Sets are drawn near the edge
// of legality: egg, event and level-gated moves, event IVs and EVs, odd
// levels, genders and abilities.
//
//   node tests/cpp/fuzz_validator.cjs SETS TEAMS SEED [--showdown PATH] > cases.txt
//
// Each line: "set" or "team", then per set the hoenn enum values
// species ability item nature level gender shiny ivs[6] evs[6] moves[4]
// (Stats order, moves padded with 0), then the verdict (0 legal, 1 not,
// 2 Showdown threw) and, after " | ", Showdown's problems.
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');

const hoenn = path.join(os.homedir(), 'hoenn');
const args = process.argv.slice(2);
let showdown = path.join(hoenn, 'showdown');
const si = args.indexOf('--showdown');
if (si >= 0) showdown = path.resolve(args.splice(si, 2)[1]);  // require() reads a bare relative path as a package
const [N_SETS, N_TEAMS, SEED] = args.map(Number);
const {Dex, toID} = require(path.join(showdown, 'dist/sim'));
const {TeamValidator} = require(path.join(showdown, 'dist/sim/team-validator'));
const v = TeamValidator.get('gen3ou');
const dex = v.dex;

let state = SEED >>> 0;
const rand = () => {
  state = (state + 0x6D2B79F5) >>> 0;
  let t = state;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const int = n => Math.floor(rand() * n);
const pick = a => a[int(a.length)];
const chance = p => rand() < p;

const names = fs.readFileSync(path.join(hoenn, 'src/data/names.hpp'), 'utf8');
const ids = array => [...names.match(new RegExp(array + '\\[[A-Z0-9]+\\] = \\{([\\s\\S]*?)\\n\\};'))[1]
  .matchAll(/"([^"]*)"/g)].map(x => x[1]);
const enumNames = (file, e) => fs.readFileSync(path.join(hoenn, 'src/data', file), 'utf8')
  .match(new RegExp(`enum class ${e} : \\w+ \\{([\\s\\S]*?)\\n\\};`))[1]
  .split('\n').map(s => s.trim().replace(/,.*$/, '')).filter(s => /^[A-Z]/.test(s));
const MOVES = enumNames('moves.hpp', 'Move');
const ITEMS = enumNames('items.hpp', 'Item');
const NATURES = enumNames('natures.hpp', 'Nature');
const speciesIds = ids('SPECIES_IDS');
const moveIds = ids('MOVE_IDS');
const abilityIds = ids('ABILITY_IDS');
const itemNames = [...names.match(/ITEM_IDS\[\d+\] = \{([\s\S]*?)\n\};/)[1]
  .matchAll(/\{"([^"]*)", Item::(\w+)\}/g)].map(x => [x[1], x[2]]);
const MOVE_ALIASES = {
  smellingsalt: 'smellingsalts', faintattack: 'feintattack',
  hijumpkick: 'highjumpkick', vicegrip: 'visegrip',
};
const STATS = ['hp', 'atk', 'def', 'spe', 'spa', 'spd'];

// Showdown name for each hoenn move.
const moveName = MOVES.map((n, i) => {
  if (!i) return null;
  if (n.startsWith('HiddenPower') && n !== 'HiddenPower') return 'Hidden Power ' + n.slice(11);
  return dex.moves.get(MOVE_ALIASES[moveIds[i]] || moveIds[i]).name;
});
const hpTyped = MOVES.map((n, i) => i).filter(i => MOVES[i].startsWith('HiddenPower') && MOVES[i] !== 'HiddenPower');
const moveIndex = {};
MOVES.forEach((n, i) => { if (i && !n.startsWith('HiddenPower')) moveIndex[toID(moveName[i])] = i; });
moveIndex.hiddenpower = MOVES.indexOf('HiddenPower');
// Items hoenn names one for one (not Other or Mail).
const items = ITEMS.map((n, i) => [n, i]).filter(([n]) => !['Other', 'Mail'].includes(n))
  .map(([n, i]) => [n === 'None' ? '' : itemNames.find(([, e]) => e === n)?.[0], i])
  .filter(([id]) => id === '' || (id && dex.items.get(id).exists));
const abilities = abilityIds.map((id, i) => [id ? dex.abilities.get(id).name : '', i]).slice(1);

const species = speciesIds.map((id, i) => [id, i]).slice(1).map(([id, i]) => {
  const s = dex.species.get(id);
  // Moves by how they're learned in gen 3, over the chain.
  const free = new Set(), gated = new Set();
  for (const {learnset} of dex.species.getFullLearnset(s.id)) {
    for (const m in learnset) {
      if (!(m in moveIndex)) continue;
      for (const src of learnset[m]) {
        if (src[0] !== '3') continue;
        if ('MT'.includes(src[1])) free.add(m);
        else gated.add(m);
      }
    }
  }
  const events = [];
  for (let e = s; e?.exists; e = e.prevo ? dex.species.get(e.prevo) : null) {
    for (const ev of dex.species.getLearnsetData(e.id).eventData || []) if (ev.generation === 3) events.push(ev);
  }
  if (s.id === 'deoxysattack' || s.id === 'deoxysdefense' || s.id === 'deoxysspeed') {
    events.push(...(dex.species.getLearnsetData('deoxys').eventData || []).filter(e => e.generation === 3));
  }
  return {s, i, free: [...free], gated: [...gated].filter(m => !free.has(m)), events};
});

function randomSet() {
  const sp = pick(species);
  const s = sp.s;
  const ev = sp.events.length && chance(0.4) ? pick(sp.events) : null;
  const level = ev?.level && chance(0.7) ? Math.max(ev.level, chance(0.5) ? 100 : ev.level + int(100 - ev.level + 1))
    : chance(0.85) ? 100 : pick([1, 4, 5, 10, 20, 30, 50, int(100) + 1]);
  const abilityNames = Object.values(s.abilities);
  let ability = chance(0.9) ? pick(abilityNames) : pick(abilities)[0];
  if (ev?.abilities && chance(0.7)) ability = ev.abilities[0] && dex.abilities.get(ev.abilities[0]).name;
  const item = chance(0.1) ? ['', 0] : pick(items);
  const nature = ev?.nature && chance(0.7) ? ev.nature : pick(NATURES);
  const gender = ev?.gender && chance(0.7) ? ev.gender : pick(['', '', 'M', 'F']);
  const shiny = ev?.shiny === true ? chance(0.8) : chance(0.08);
  let ivs;
  if (ev?.ivs && chance(0.8)) ivs = Object.fromEntries(STATS.map(k => [k, k in ev.ivs ? ev.ivs[k] : 31]));
  else if (chance(0.5)) ivs = Object.fromEntries(STATS.map(k => [k, 31]));
  else if (chance(0.5)) ivs = Object.fromEntries(STATS.map(k => [k, pick([30, 31, 31])]));
  else ivs = Object.fromEntries(STATS.map(k => [k, int(32)]));
  let evs;
  const r = rand();
  if (r < 0.35) {
    evs = Object.fromEntries(STATS.map(k => [k, 0]));
    const ks = [...STATS].sort(() => rand() - 0.5);
    evs[ks[0]] = 252; evs[ks[1]] = 252; evs[ks[2]] = 4;
  } else if (r < 0.6) {
    // Event-friendly: multiples of 10 up to 100, usually within 510.
    evs = Object.fromEntries(STATS.map(k => [k, 10 * int(chance(0.8) ? 9 : 11)]));
  } else if (r < 0.85) {
    evs = Object.fromEntries(STATS.map(k => [k, 0]));
    let left = 510;
    for (const k of STATS) { const x = Math.min(left, 4 * int(64)); evs[k] = x; left -= x; }
  } else if (r < 0.88) {
    evs = Object.fromEntries(STATS.map(k => [k, 0]));
  } else {
    evs = Object.fromEntries(STATS.map(k => [k, int(256)]));
  }
  // Moves: mostly from the species, leaning on egg/event/level moves.
  const n = chance(0.8) ? 4 : 1 + int(4);
  const pool = s.id === 'smeargle' ? Object.keys(moveIndex) : null;
  const moves = new Set();
  if (ev?.moves && chance(0.6)) for (const m of ev.moves) if (m in moveIndex && moves.size < n) moves.add(m);
  let guard = 0;
  while (moves.size < n && guard++ < 40) {
    let m;
    const q = rand();
    if (pool) m = pick(pool);
    else if (q < 0.45 && sp.gated.length) m = pick(sp.gated);
    else if (q < 0.93 && sp.free.length) m = pick(sp.free);
    else m = pick(Object.keys(moveIndex));
    moves.add(m);
  }
  // Clause bait: a trap with an accuracy drop, Baton Pass with boosts.
  if (chance(0.05)) { moves.add(pick(['meanlook', 'block', 'spiderweb'])); moves.add(pick(['sandattack', 'smokescreen', 'flash', 'mudslap', 'kinesis'])); }
  if (chance(0.08)) { moves.add('batonpass'); moves.add(pick(['agility', 'swordsdance', 'calmmind', 'dragondance', 'ancientpower', 'substitute'])); }
  const moveNums = [...moves].slice(0, 4).map(m => {
    if (m === 'hiddenpower' && chance(0.5)) return pick(hpTyped);
    return moveIndex[m];
  });
  if (chance(0.02) && moveNums.length < 4) moveNums.push(moveNums[0]); // duplicate
  return {
    nums: [sp.i, abilities.find(([a]) => a === ability)?.[1] ?? 0, item[1], NATURES.indexOf(nature), level,
      gender === 'M' ? 1 : gender === 'F' ? 2 : 0, shiny ? 1 : 0, ...STATS.map(k => ivs[k]), ...STATS.map(k => evs[k]),
      ...[0, 1, 2, 3].map(i => moveNums[i] || 0)],
    set: () => ({
      name: '', species: s.name, ability: ability || '', item: item[0] ? dex.items.get(item[0]).name : '', nature,
      level, gender, shiny, ivs: {...Object.fromEntries(STATS.map(k => [k, ivs[k]]))},
      evs: {...Object.fromEntries(STATS.map(k => [k, evs[k]]))}, moves: moveNums.map(m => moveName[m]),
    }),
  };
}

const out = [];
const verdict = f => {
  try {
    const p = f();
    return p ? [1, p.join(' / ')] : [0, ''];
  } catch (e) {
    return [2, String(e.message).split('\n')[0]];
  }
};
const legal = [];
for (let k = 0; k < N_SETS; k++) {
  const x = randomSet();
  const [code, why] = verdict(() => v.validateSet(x.set(), {}));
  if (code === 0) legal.push(x);
  out.push(`set ${x.nums.join(' ')} ${code} | ${why}`);
}
for (let k = 0; k < N_TEAMS && legal.length; k++) {
  const n = 1 + int(6);
  const team = [];
  for (let j = 0; j < n; j++) team.push(chance(0.9) ? pick(legal) : randomSet());
  const [code, why] = verdict(() => v.validateTeam(team.map(x => x.set())));
  out.push(`team ${n} ${team.map(x => x.nums.join(' ')).join(' ')} ${code} | ${why}`);
}
process.stdout.write(out.join('\n') + '\n');

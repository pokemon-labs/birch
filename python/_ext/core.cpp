// The package's top level, `birch` (python/__init__.py re-exports it): hoenn's
// battle as Python objects, its data, and team files. Built by CMake as
// python/_ext/_core.
//
// Battle. hoenn's structs, every field read and written in place (fields.hpp):
// `battle.sides[0].pokemon[2].hp = 50` changes the battle. Enums and IDs are
// ints; the names come from the lookups below. Battle and Durations are also
// their raw bytes: `Battle(b)` and `battle.bytes()`.
//
//   b = birch.init_battle(seed, p1_sets, p2_sets)
//   c1, c2 = birch.choices(b, 0), birch.choices(b, 1)
//   r = birch.update(b, c1[0], c2[0])    # no log, no chance, no calc
//
// Data. A human lookup per kind, and its numpy twin for loops, the same
// fields indexed by ID (read-only, row 0 the None row, all zero):
//
//   move_data(m).bp           move_table.bp[m]
//   species_data(s).types[0]  species_table.types[s, 0]
//   item_data(i).effect       item_table.effect[i]
//   effectiveness(a, d)       effectiveness_table[a, d]   (tenths: 0, 5, 10, 20)
//
// species_table.base_stats is [SPECIES, 6] in hoenn's order (hp, atk, def,
// spe, spa, spd). Names: `<kind>_name(id)` and `<kind>_id(name)` for species,
// move, item, ability, type and nature; `_id` takes a display name or a
// Showdown ID ("Choice Band", "choiceband") and raises KeyError.
//
// Teams. `load_teams(path)` and `parse_teams(text)` read Showdown exports with
// hoenn's parser, the env's (src/env.hpp's load_teams), and return (teams,
// errors): a Team per team that parses (`format`, `folder` and `name` from a
// header like "=== [gen3ou] my_teams/some team ===", "" when missing, and
// `sets`, its Sets in file order, the lead first), and a string per team that
// doesn't. The parser fills in hoenn's defaults (EVs 0, IVs 31 or the Hidden
// Power type's, nature Hardy, the inferred ability), draws a gender when the
// export doesn't give one, and drops nicknames. No legality checks.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "chance.hpp"
#include "data.hpp"
#include "data/display.hpp"
#include "data/names.hpp"
#include "fields.hpp"
#include "helpers.hpp"
#include "mechanics.hpp"
#include "showdown.hpp"

namespace py = pybind11;
using namespace hoenn;
using birch::fields::finish;

namespace {

// ---------------------------------------------------------------------------
// Names

std::string title(std::string_view id) {
  std::string s(id);
  if (!s.empty()) s[0] = char(std::toupper(uint8_t(s[0])));
  return s;
}

std::string type_display(uint8_t t) {
  return t == uint8_t(Type::Mystery) ? "???" : title(names::TYPE_IDS[t]);
}

// Display name and Showdown ID -> value, per kind. A display name whose ID two
// values share (Nidoran♀, Nidoran♂) only finds by their own IDs.
struct Names {
  std::vector<std::string> display;
  std::unordered_map<std::string, int> ids;
  std::unordered_map<std::string, int> by_display;
  std::unordered_set<std::string> clashes;

  void add(int value, std::string_view display_name, std::string_view id = {}) {
    if (size_t(value) >= display.size()) display.resize(value + 1);
    display[value] = std::string(display_name);
    const std::string d = showdown::to_id(display_name);
    if (const auto [it, fresh] = by_display.emplace(d, value); !fresh && it->second != value) clashes.insert(d);
    if (!id.empty()) ids.emplace(std::string(id), value);
  }
  // After the last add: display IDs join the explicit ones.
  void done() {
    for (const auto& [d, value] : by_display) {
      if (!clashes.contains(d)) ids.emplace(d, value);
    }
    ids.erase("");
  }
  const std::string& name(const char* kind, long long value) const {
    if (value < 0 || size_t(value) >= display.size()) {
      throw py::value_error(std::string(kind) + " " + std::to_string(value) + " is out of range");
    }
    return display[value];
  }
  int id(const char* kind, std::string_view name) const {
    const auto it = ids.find(showdown::to_id(name));
    if (it == ids.end()) throw py::key_error(std::string("no ") + kind + " named " + std::string(name));
    return it->second;
  }
};

struct AllNames {
  Names species, move, item, ability, type, nature;
};

const AllNames& all_names() {
  static const AllNames n = [] {
    AllNames n;
    for (uint16_t i = 0; i < SPECIES; i++) n.species.add(i, display::SPECIES_NAMES[i], names::SPECIES_IDS[i]);
    for (uint16_t i = 0; i < MOVES; i++) n.move.add(i, display::MOVE_NAMES[i], names::MOVE_IDS[i]);
    for (const auto& [from, to] : showdown::detail::MOVE_ALIASES) {
      n.move.ids.emplace(std::string(from), n.move.ids.at(std::string(to)));
    }
    for (uint8_t i = 0; i < ITEMS; i++) n.item.add(i, display::ITEM_NAMES[i]);
    for (const names::ItemName& it : names::ITEM_IDS) n.item.ids.emplace(std::string(it.id), int(it.item));
    for (uint8_t i = 0; i < ABILITIES; i++) n.ability.add(i, display::ABILITY_NAMES[i], names::ABILITY_IDS[i]);
    for (uint8_t i = 0; i < TYPES; i++) n.type.add(i, type_display(i), names::TYPE_IDS[i]);
    for (uint8_t i = 0; i < NATURES; i++) {
      n.nature.add(i, title(showdown::detail::NATURE_IDS[i]), showdown::detail::NATURE_IDS[i]);
    }
    for (Names* k : {&n.species, &n.move, &n.item, &n.ability, &n.type, &n.nature}) k->done();
    return n;
  }();
  return n;
}

// ---------------------------------------------------------------------------
// Data

template <class E> E checked_id(const char* kind, long long v, long long count) {
  if (v < 1 || v >= count) throw py::value_error(std::string(kind) + " " + std::to_string(v) + " is out of range");
  return E(v);
}

template <class T> py::array_t<T> zeros(std::vector<py::ssize_t> shape) {
  py::array_t<T> a(shape);
  std::fill(a.mutable_data(), a.mutable_data() + a.size(), T{});
  return a;
}

py::object frozen(py::array a) {
  a.attr("setflags")(py::arg("write") = false);
  return a;
}

py::object table(py::dict fields) {
  return py::module_::import("types").attr("SimpleNamespace")(**fields);
}

py::object move_table() {
  const py::ssize_t n = MOVES;
  auto effect = zeros<uint8_t>({n}), bp = zeros<uint8_t>({n}), type = zeros<uint8_t>({n}),
       accuracy = zeros<uint8_t>({n}), pp = zeros<uint8_t>({n}), chance = zeros<uint8_t>({n}),
       target = zeros<uint8_t>({n}), flags = zeros<uint8_t>({n}), extra = zeros<uint8_t>({n});
  auto priority = zeros<int8_t>({n});
  for (uint16_t m = 1; m < MOVES; m++) {
    const MoveData& d = get(Move(m));
    effect.mutable_data()[m] = uint8_t(d.effect);
    bp.mutable_data()[m] = d.bp;
    type.mutable_data()[m] = uint8_t(d.type);
    accuracy.mutable_data()[m] = d.accuracy;
    pp.mutable_data()[m] = d.pp;
    chance.mutable_data()[m] = d.chance;
    target.mutable_data()[m] = uint8_t(d.target);
    priority.mutable_data()[m] = d.priority;
    flags.mutable_data()[m] = d.flags;
    extra.mutable_data()[m] = d.extra;
  }
  py::dict f;
  f["effect"] = frozen(effect);
  f["bp"] = frozen(bp);
  f["type"] = frozen(type);
  f["accuracy"] = frozen(accuracy);
  f["pp"] = frozen(pp);
  f["chance"] = frozen(chance);
  f["target"] = frozen(target);
  f["priority"] = frozen(priority);
  f["flags"] = frozen(flags);
  f["extra"] = frozen(extra);
  return table(f);
}

py::object species_table() {
  const py::ssize_t n = SPECIES;
  auto base_stats = zeros<uint8_t>({n, 6}), types = zeros<uint8_t>({n, 2}), abilities = zeros<uint8_t>({n, 2});
  auto gender_ratio = zeros<uint8_t>({n});
  auto weight = zeros<uint16_t>({n});
  for (uint16_t s = 1; s < SPECIES; s++) {
    const SpeciesData& d = get(Species(s));
    const uint8_t row[6] = {d.stats.hp, d.stats.atk, d.stats.def, d.stats.spe, d.stats.spa, d.stats.spd};
    for (size_t i = 0; i < 6; i++) base_stats.mutable_data()[s * 6 + i] = row[i];
    for (size_t i = 0; i < 2; i++) {
      types.mutable_data()[s * 2 + i] = uint8_t(d.types[i]);
      abilities.mutable_data()[s * 2 + i] = uint8_t(d.abilities[i]);
    }
    gender_ratio.mutable_data()[s] = d.gender_ratio;
    weight.mutable_data()[s] = d.weight;
  }
  py::dict f;
  f["base_stats"] = frozen(base_stats);
  f["types"] = frozen(types);
  f["abilities"] = frozen(abilities);
  f["gender_ratio"] = frozen(gender_ratio);
  f["weight"] = frozen(weight);
  return table(f);
}

py::object item_table() {
  const py::ssize_t n = ITEMS;
  auto effect = zeros<uint8_t>({n}), param = zeros<uint8_t>({n});
  for (uint8_t i = 1; i < ITEMS; i++) {
    effect.mutable_data()[i] = uint8_t(get(Item(i)).effect);
    param.mutable_data()[i] = get(Item(i)).param;
  }
  py::dict f;
  f["effect"] = frozen(effect);
  f["param"] = frozen(param);
  return table(f);
}

py::object effectiveness_table() {
  auto chart = zeros<uint8_t>({py::ssize_t(TYPES), py::ssize_t(TYPES)});
  for (uint8_t a = 0; a < TYPES; a++) {
    for (uint8_t d = 0; d < TYPES; d++) chart.mutable_data()[a * TYPES + d] = uint8_t(effectiveness(Type(a), Type(d)));
  }
  return frozen(chart);
}

// ---------------------------------------------------------------------------
// Teams

struct Team {
  std::string format, folder, name;
  py::list sets;
};

Team team_of(const showdown::Team& team) {
  std::string_view name = team.name, format, folder;
  if (name.starts_with('[')) {
    if (const size_t close = name.find(']'); close != name.npos) {
      format = name.substr(1, close - 1);
      name.remove_prefix(close + 1);
      while (name.starts_with(' ')) name.remove_prefix(1);
    }
  }
  if (const size_t slash = name.find('/'); slash != name.npos) {
    folder = name.substr(0, slash);
    name.remove_prefix(slash + 1);
  }
  Team t{std::string(format), std::string(folder), std::string(name), py::list()};
  for (const helpers::Pokemon& p : team.pokemon) t.sets.append(py::cast(p));
  return t;
}

py::tuple parse_teams(const std::string& text) {
  RNG rng{0};
  py::list teams, errors;
  for (const auto& team : showdown::parse_teams(text, rng)) {
    if (team.value) {
      teams.append(py::cast(team_of(*team.value)));
    } else {
      errors.append(team.error);
    }
  }
  return py::make_tuple(teams, errors);
}

py::tuple load_teams(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("can't read " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return parse_teams(ss.str());
}

// ---------------------------------------------------------------------------
// Battle

Player player_of(int p) {
  if (p != 0 && p != 1) throw py::value_error("player is 0 (P1) or 1 (P2)");
  return Player(p);
}

template <class T> py::bytes bytes_of(const T& t) {
  return py::bytes(reinterpret_cast<const char*>(&t), sizeof(T));
}

template <class T> T from_bytes(const py::bytes& b) {
  const std::string_view s = b;
  if (s.size() != sizeof(T)) {
    throw py::value_error("expected " + std::to_string(sizeof(T)) + " bytes, got " + std::to_string(s.size()));
  }
  T t;
  std::memcpy(&t, s.data(), sizeof(T));
  return t;
}

std::vector<helpers::Pokemon> sets_of(const py::sequence& seq) {
  std::vector<helpers::Pokemon> out;
  for (const py::handle h : seq) out.push_back(h.cast<helpers::Pokemon>());
  return out;
}

std::string choice_label(const Battle& b, int p, Choice c) {
  const Side& side = b.sides[uint8_t(player_of(p))];
  const AllNames& n = all_names();
  switch (c.type()) {
  case Choice::Pass: return "pass";
  case Choice::Move:
    if (c.data() == 0) return "move (forced)";
    if (c.data() > 4) break;
    return "move " + n.move.display[uint16_t(side.active.moves[c.data() - 1].id)];
  case Choice::Switch:
    if (c.data() < 2 || c.data() > 6) break;
    return "switch " + n.species.display[uint16_t(side.get(c.data()).species)];
  }
  return "invalid choice " + std::to_string(c.bits);
}

// ---------------------------------------------------------------------------
// The bindings

void bind_structs(py::module_& m) {
  birch::fields::bind_array(m);

  py::class_<Stats> stats(m, "Stats", "Six stats in hoenn's order: hp, atk, def_, spe, spa, spd.");
  stats.def(py::init([](uint16_t hp, uint16_t atk, uint16_t def, uint16_t spe, uint16_t spa, uint16_t spd) {
              return Stats{hp, atk, def, spe, spa, spd};
            }),
            py::arg("hp") = 0, py::arg("atk") = 0, py::arg("def_") = 0, py::arg("spe") = 0,
            py::arg("spa") = 0, py::arg("spd") = 0);
  FIELD(stats, hp);
  FIELD(stats, atk);
  FIELD_AS(stats, "def_", def);
  FIELD(stats, spe);
  FIELD(stats, spa);
  FIELD(stats, spd);
  finish(stats);

  py::class_<BaseStats> base(m, "BaseStats", "A species' base stats, in hoenn's order.");
  base.def(py::init<>());
  FIELD(base, hp);
  FIELD(base, atk);
  FIELD_AS(base, "def_", def);
  FIELD(base, spe);
  FIELD(base, spa);
  FIELD(base, spd);
  finish(base);

  py::class_<Boosts> boosts(m, "Boosts", "Stat stages, -6 to 6.");
  boosts.def(py::init<>());
  FIELD(boosts, atk);
  FIELD_AS(boosts, "def_", def);
  FIELD(boosts, spe);
  FIELD(boosts, spa);
  FIELD(boosts, spd);
  FIELD(boosts, acc);
  FIELD(boosts, eva);
  finish(boosts);

  py::class_<MoveSlot> slot(m, "MoveSlot", "A move and its PP.");
  slot.def(py::init<>());
  FIELD(slot, id);
  FIELD(slot, pp);
  finish(slot);

  py::class_<Status> status(m, "Status", "The major status byte (data.hpp).");
  status.def(py::init<>()).def(py::init([](uint8_t bits) { return Status{bits}; }), py::arg("bits"));
  FIELD(status, bits);
  status.def_property_readonly("sleep", &Status::sleep)
      .def_property_readonly("asleep", &Status::asleep)
      .def_property_readonly("self_inflicted", &Status::self_inflicted)
      .def_property_readonly("poisoned", &Status::poisoned)
      .def_property_readonly("badly_poisoned", &Status::badly_poisoned)
      .def_property_readonly("burned", &Status::burned)
      .def_property_readonly("frozen", &Status::frozen)
      .def_property_readonly("paralyzed", &Status::paralyzed);
  finish(status);

  py::class_<Personality> personality(m, "Personality", "Gender (bits 0-1) and nature (bits 2-6).");
  personality.def(py::init<>());
  FIELD(personality, bits);
  personality.def_property_readonly("gender", [](const Personality& p) { return int(p.gender()); })
      .def_property_readonly("nature", [](const Personality& p) { return int(p.nature()); });
  finish(personality);

  py::class_<Choice> choice(m, "Choice", "A choice: type (0 pass, 1 move, 2 switch) in bits 0-1, data above.");
  choice.def(py::init<>())
      .def(py::init([](uint8_t bits) { return Choice{bits}; }), py::arg("bits"))
      .def_static("pass_", &Choice::pass)
      .def_static("move", &Choice::move, py::arg("slot"), "A move slot, 1-4; 0 is Struggle or a forced move.")
      .def_static("switch", &Choice::swap, py::arg("slot"), "A SLOT, 2-6.");
  FIELD(choice, bits);
  choice.def_property_readonly("type", [](Choice c) { return int(c.type()); })
      .def_property_readonly("data", &Choice::data);
  finish(choice);
  py::implicitly_convertible<py::int_, Choice>();

  py::class_<Result> result(m, "Result", "An update's outcome: type (0 none, 1 win, 2 lose, 3 tie, 4 error) "
                                         "and each player's next choice type.");
  result.def(py::init<>());
  FIELD(result, bits);
  result.def_property_readonly("type", [](Result r) { return int(r.type()); })
      .def_property_readonly("p1", [](Result r) { return int(r.p1()); })
      .def_property_readonly("p2", [](Result r) { return int(r.p2()); })
      .def_property_readonly("over", &Result::over);
  finish(result);

  py::class_<Pokemon> pokemon(m, "Pokemon", "A party Pokémon (data.hpp).");
  pokemon.def(py::init<>());
  FIELD(pokemon, stats);
  FIELD(pokemon, moves);
  FIELD(pokemon, hp);
  FIELD(pokemon, species);
  FIELD(pokemon, types);
  FIELD(pokemon, level);
  FIELD(pokemon, status);
  FIELD(pokemon, item);
  FIELD(pokemon, ability);
  FIELD(pokemon, happiness);
  FIELD(pokemon, personality);
  FIELD(pokemon, hidden_power);
  FIELD(pokemon, hidden_power_type);
  pokemon.def("valid", &Pokemon::valid);
  finish(pokemon);

  py::class_<Volatiles> volatiles(m, "Volatiles", "The active Pokémon's volatiles (data.hpp). `kind` is "
                                                  "Volatiles::Kind: 0 none, 1 rage, 2 destiny bond, 3 grudge, "
                                                  "4 recharge, 5 charge, 6 on air, 7 underground, 8 underwater, "
                                                  "9 thrash, 10 uproar, 11 rollout, 12 bide.");
  volatiles.def(py::init<>());
  FIELD(volatiles, bide_damage);
  FIELD(volatiles, choice_move);
  FIELD(volatiles, encored_move);
  FIELD(volatiles, disabled_move);
  FIELD(volatiles, last_move);
  FIELD(volatiles, kind);
  FIELD(volatiles, lock);
  FIELD(volatiles, taunt);
  FIELD(volatiles, encore_timer);
  FIELD(volatiles, wrapped);
  FIELD(volatiles, move_actions);
  FIELD(volatiles, substitute_hp);
  FIELD(volatiles, disable_timer);
  FIELD(volatiles, fury_cutter);
  FIELD(volatiles, locked_move);
  FIELD(volatiles, perish_song);
  FIELD(volatiles, stall);
  FIELD(volatiles, protect_uses);
  FIELD(volatiles, wrapped_move);
  FIELD(volatiles, confusion);
  FIELD(volatiles, lock_on);
  FIELD(volatiles, first_turn);
  FIELD(volatiles, last_used_move);
  FIELD(volatiles, last_used_type);
  FIELD(volatiles, yawn);
  FIELD(volatiles, last_taken_move);
  FIELD(volatiles, last_taken_from);
  FIELD(volatiles, mimicked);
  FIELD(volatiles, lock_on_target);
  FIELD(volatiles, status_counter);
  FIELD(volatiles, truant);
  FIELD(volatiles, encored_slot);
  FIELD(volatiles, stockpile);
  FIELD(volatiles, wrapper_gone);
  FIELD(volatiles, flinched);
  FIELD(volatiles, infatuated);
  FIELD(volatiles, focus_energy);
  FIELD(volatiles, transformed);
  FIELD(volatiles, substitute);
  FIELD(volatiles, escape_prevention);
  FIELD(volatiles, nightmare);
  FIELD(volatiles, cursed);
  FIELD(volatiles, foresight);
  FIELD(volatiles, defense_curl);
  FIELD(volatiles, torment);
  FIELD(volatiles, leech_seed);
  FIELD(volatiles, minimized);
  FIELD(volatiles, charged_up);
  FIELD(volatiles, rooted);
  FIELD(volatiles, imprisoned_others);
  FIELD(volatiles, mud_sport);
  FIELD(volatiles, water_sport);
  FIELD(volatiles, flash_fire);
  FIELD(volatiles, renewed_lock);
  FIELD(volatiles, renewed_fury_cutter);
  volatiles.def("valid", &Volatiles::valid);
  finish(volatiles);

  py::class_<ActivePokemon> active(m, "ActivePokemon", "The battle copy of the active Pokémon (data.hpp).");
  active.def(py::init<>());
  FIELD(active, stats);
  FIELD(active, moves);
  FIELD(active, species);
  FIELD(active, types);
  FIELD(active, ability);
  FIELD(active, hidden_power);
  FIELD(active, hidden_power_type);
  FIELD(active, boosts);
  FIELD(active, volatiles);
  active.def("valid", &ActivePokemon::valid);
  finish(active);

  py::class_<SideConditions> conditions(m, "SideConditions", "Per-side timers; 0 is inactive.");
  conditions.def(py::init<>());
  FIELD(conditions, spikes);
  FIELD(conditions, reflect);
  FIELD(conditions, light_screen);
  FIELD(conditions, safeguard);
  FIELD(conditions, mist);
  FIELD(conditions, wish);
  FIELD(conditions, wisher);
  FIELD(conditions, future_sight);
  FIELD(conditions, future_user);
  conditions.def("valid", &SideConditions::valid);
  finish(conditions);

  py::class_<Side> side(m, "Side", "One player's side. `order` maps SLOTs (1-6) to 1-based `pokemon` indexes.");
  side.def(py::init<>());
  FIELD(side, pokemon);
  FIELD(side, active);
  FIELD(side, future_sight_damage);
  FIELD(side, future_sight_move);
  FIELD(side, order);
  FIELD(side, conditions);
  FIELD(side, recycle_item);
  FIELD(side, knocked_off);
  FIELD(side, attract_source);
  FIELD(side, truant_turn);
  side.def(
      "get",
      [](py::object self, int s) {
        Side& sd = self.cast<Side&>();
        if (s < 1 || s > 6) throw py::index_error("SLOT is 1-6");
        return py::cast(&sd.get(uint8_t(s)), py::return_value_policy::reference_internal, self);
      },
      py::arg("slot"), "The Pokémon in SLOT `slot` (1-6), in place.");
  side.def("valid", &Side::valid);
  finish(side);

  py::class_<Field> field(m, "Field", "Weather: 0 none, 1 rain, 2 sun, 3 sandstorm, 4 hail.");
  field.def(py::init<>());
  FIELD(field, weather);
  FIELD(field, weather_turns);
  FIELD(field, permanent);
  field.def("valid", &Field::valid);
  finish(field);

  py::class_<Request> request(m, "Request", "What survives a mid-turn request (data.hpp).");
  request.def(py::init<>());
  FIELD(request, move);
  FIELD(request, choice);
  FIELD(request, phase);
  FIELD(request, first);
  FIELD(request, next);
  FIELD(request, quick_claw);
  request.def("valid", &Request::valid);
  finish(request);

  py::class_<RNG> rng(m, "RNG", "SplitMix64.");
  rng.def(py::init([](uint64_t seed) { return RNG{seed}; }), py::arg("seed") = 0);
  FIELD(rng, seed);
  finish(rng);

  py::class_<Battle> battle(m, "Battle", "hoenn's Battle: all zero, or from its raw bytes.");
  battle.def(py::init<>())
      .def(py::init(&from_bytes<Battle>), py::arg("data"))
      .def("bytes", &bytes_of<Battle>, "The raw bytes.")
      .def("valid", &Battle::valid);
  FIELD(battle, sides);
  FIELD(battle, rng);
  FIELD(battle, turn);
  FIELD(battle, field);
  FIELD(battle, request);
  finish(battle);

  py::class_<Durations> durations(m, "Durations", "The hidden counters per side (chance.hpp).");
  py::class_<Durations::Side> duration_side(durations, "Side", "One side's counters; `sleep` by SLOT.");
  duration_side.def(py::init<>());
  FIELD(duration_side, sleep);
  FIELD(duration_side, confusion);
  FIELD(duration_side, disable);
  FIELD(duration_side, encore);
  FIELD(duration_side, binding);
  FIELD(duration_side, attacking);
  finish(duration_side);
  durations.def(py::init<>())
      .def(py::init(&from_bytes<Durations>), py::arg("data"))
      .def("bytes", &bytes_of<Durations>, "The raw bytes.");
  FIELD(durations, p1);
  FIELD(durations, p2);
  finish(durations);

  py::class_<HiddenPower> hp(m, "HiddenPower", "Hidden Power from IVs: the typed move and its power.");
  hp.def(py::init<>());
  FIELD(hp, move);
  FIELD(hp, power);
  finish(hp);

  py::class_<MoveData> move_data(m, "MoveData", "A move's data (data/moves.hpp).");
  FIELD(move_data, effect);
  FIELD(move_data, bp);
  FIELD(move_data, type);
  FIELD(move_data, accuracy);
  FIELD(move_data, pp);
  FIELD(move_data, chance);
  FIELD(move_data, target);
  FIELD(move_data, priority);
  FIELD(move_data, flags);
  FIELD(move_data, extra);
  finish(move_data);

  py::class_<SpeciesData> species_data(m, "SpeciesData", "A species' data (data/species.hpp).");
  FIELD(species_data, stats);
  FIELD(species_data, types);
  FIELD(species_data, abilities);
  FIELD(species_data, gender_ratio);
  FIELD(species_data, weight);
  finish(species_data);

  py::class_<ItemData> item_data(m, "ItemData", "An item's hold effect and its parameter.");
  FIELD(item_data, effect);
  FIELD(item_data, param);
  finish(item_data);

  py::class_<helpers::Pokemon> set(m, "Set", "A team's set (helpers.hpp): `hp` None for full, the rest as "
                                             "a party Pokémon starts.");
  set.def(py::init<>());
  FIELD(set, species);
  FIELD(set, moves);
  FIELD(set, item);
  FIELD(set, ability);
  FIELD(set, level);
  FIELD(set, nature);
  FIELD(set, ivs);
  FIELD(set, evs);
  FIELD(set, gender);
  FIELD(set, happiness);
  FIELD(set, hp);
  FIELD(set, status);
  finish(set);

  py::class_<Team>(m, "Team", "A parsed team: `format`, `folder`, `name` and `sets` (a list of Set).")
      .def_readonly("format", &Team::format)
      .def_readonly("folder", &Team::folder)
      .def_readonly("name", &Team::name)
      .def_readwrite("sets", &Team::sets)
      .def("__repr__", [](const Team& t) {
        return "Team(format=" + std::string(py::repr(py::str(t.format))) + ", folder=" +
               std::string(py::repr(py::str(t.folder))) + ", name=" + std::string(py::repr(py::str(t.name))) +
               ", " + std::to_string(t.sets.size()) + " sets)";
      });
}

void bind_names(py::module_& m) {
  const auto bind = [&m](const char* kind, const Names AllNames::* names) {
    m.def((std::string(kind) + "_name").c_str(),
          [kind, names](long long v) { return (all_names().*names).name(kind, v); }, py::arg("id"));
    m.def((std::string(kind) + "_id").c_str(),
          [kind, names](const std::string& s) { return (all_names().*names).id(kind, s); }, py::arg("name"));
  };
  bind("species", &AllNames::species);
  bind("move", &AllNames::move);
  bind("item", &AllNames::item);
  bind("ability", &AllNames::ability);
  bind("type", &AllNames::type);
  bind("nature", &AllNames::nature);
}

void bind_functions(py::module_& m) {
  m.def(
      "move_data", [](long long v) { return get(checked_id<Move>("move", v, MOVES)); }, py::arg("move"));
  m.def(
      "species_data", [](long long v) { return get(checked_id<Species>("species", v, SPECIES)); },
      py::arg("species"));
  m.def(
      "item_data", [](long long v) { return get(checked_id<Item>("item", v, ITEMS)); }, py::arg("item"));
  m.def(
      "effectiveness",
      [](long long a, long long d) {
        if (a < 0 || a >= TYPES || d < 0 || d >= TYPES) throw py::value_error("type out of range");
        return int(effectiveness(Type(a), Type(d)));
      },
      py::arg("attacking"), py::arg("defending"), "In tenths: 0, 5, 10 or 20.");
  m.def(
      "calc_stats",
      [](long long species, long long nature, const Stats& ivs, const Stats& evs, uint8_t level) {
        const Species s = checked_id<Species>("species", species, SPECIES);
        if (nature < 0 || nature >= NATURES) throw py::value_error("nature out of range");
        if (level < 1 || level > 100) throw py::value_error("level is 1-100");
        for (uint16_t iv : {ivs.hp, ivs.atk, ivs.def, ivs.spe, ivs.spa, ivs.spd}) {
          if (iv > 31) throw py::value_error("IVs are 0-31");
        }
        for (uint16_t ev : {evs.hp, evs.atk, evs.def, evs.spe, evs.spa, evs.spd}) {
          if (ev > 255) throw py::value_error("EVs are 0-255");
        }
        return calc_stats(s, Nature(nature), ivs, evs, level);
      },
      py::arg("species"), py::arg("nature"), py::arg("ivs"), py::arg("evs"), py::arg("level") = 100);
  m.def(
      "hidden_power",
      [](const Stats& ivs) {
        for (uint16_t iv : {ivs.hp, ivs.atk, ivs.def, ivs.spe, ivs.spa, ivs.spd}) {
          if (iv > 31) throw py::value_error("IVs are 0-31");
        }
        return hidden_power(ivs);
      },
      py::arg("ivs"));

  m.def(
      "init_battle",
      [](uint64_t seed, const py::sequence& p1, const py::sequence& p2) {
        const std::vector<helpers::Pokemon> a = sets_of(p1), b = sets_of(p2);
        for (const auto* team : {&a, &b}) {
          if (const char* why = helpers::check_side(*team)) throw py::value_error(why);
        }
        const std::optional<Battle> battle = helpers::init_battle(seed, a, b);
        if (!battle) throw py::value_error("the sets don't make a battle");
        return *battle;
      },
      py::arg("seed"), py::arg("p1"), py::arg("p2"), "A battle at turn 0 from two lists of Sets.");
  m.def(
      "requested", [](const Battle& b, int p) { return int(detail::requested(b, player_of(p))); }, py::arg("battle"),
      py::arg("player"), "The choice type `player` must make: 0 pass, 1 move, 2 switch.");
  m.def(
      "choices",
      [](const Battle& b, int p) {
        const Player player = player_of(p);
        Choice out[MAX_CHOICES] = {};
        const uint8_t n = choices(b, player, detail::requested(b, player), out);
        return std::vector<Choice>(out, out + n);
      },
      py::arg("battle"), py::arg("player"), "The legal choices for `player` (0 or 1).");
  m.def("choice_label", &choice_label, py::arg("battle"), py::arg("player"), py::arg("choice"),
        "A choice as text: \"move Surf\", \"switch Skarmory\", \"pass\".");
  m.def(
      "update",
      [](Battle& b, Choice c1, Choice c2) {
        if (!b.valid()) throw py::value_error("the battle isn't valid");
        if (!detail::legal(b, Player::P1, c1)) throw py::value_error("P1's choice isn't legal");
        if (!detail::legal(b, Player::P2, c2)) throw py::value_error("P2's choice isn't legal");
        Options<protocol::NullLog, NullChance, NullCalc> options{};
        return update(b, c1, c2, options);
      },
      py::arg("battle"), py::arg("c1"), py::arg("c2"), "One step, in place, with no log, chance or calc.");

  m.def("load_teams", &load_teams, py::arg("path"));
  m.def("parse_teams", &parse_teams, py::arg("text"));
}

} // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "hoenn's battle, data and team files (python/_ext/core.cpp).";
  m.attr("SPECIES") = int(SPECIES);
  m.attr("MOVES") = int(MOVES);
  m.attr("ITEMS") = int(ITEMS);
  m.attr("ABILITIES") = int(ABILITIES);
  m.attr("TYPES") = int(TYPES);
  m.attr("NATURES") = int(NATURES);
  m.attr("MAX_CHOICES") = int(MAX_CHOICES);
  bind_structs(m);
  bind_names(m);
  bind_functions(m);
  m.attr("move_table") = move_table();
  m.attr("species_table") = species_table();
  m.attr("item_table") = item_table();
  m.attr("effectiveness_table") = effectiveness_table();
}

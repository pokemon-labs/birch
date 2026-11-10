// String forms of hoenn's state, for reading by eye
// (tools/experiments/model_view.cpp). Nothing here is parsed back. The
// model's are model/describe.hpp's.
//
// - species(), move(), item(), ... : display names; Known's Unknown is "?",
//   None is "-".
// - battle(b, d, opts): a hoenn Battle + Durations, every field that isn't
//   zero. With opts.view set it reads a Bookkeeping's battle: unknown
//   species, moves and items print "?", the other side's HP as a percent,
//   and the fields Bookkeeping doesn't track (stats but HP, the ability
//   and nature of the party) are left out.

#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "chance.hpp"
#include "data.hpp"
#include "data/display.hpp"
#include "data/names.hpp"
#include "model/known.hpp"
#include "showdown.hpp"

namespace birch::describe {
template <class... A> std::string fmt(const char* f, A... a) {
  char buf[512];
  std::snprintf(buf, sizeof buf, f, a...);
  return buf;
}

inline std::string species(hoenn::Species s) {
  if (s == Known<hoenn::Species>::UNKNOWN) return "?";
  if (s == hoenn::Species::None) return "-";
  return std::string(hoenn::display::SPECIES_NAMES[size_t(s)]);
}
inline std::string move(hoenn::Move m) {
  if (m == Known<hoenn::Move>::UNKNOWN) return "?";
  if (m == hoenn::Move::None) return "-";
  return std::string(hoenn::display::MOVE_NAMES[size_t(m)]);
}
inline std::string item(hoenn::Item i) {
  if (i == Known<hoenn::Item>::UNKNOWN) return "?";
  if (i == hoenn::Item::None) return "-";
  return std::string(hoenn::display::ITEM_NAMES[size_t(i)]);
}
inline std::string ability(hoenn::Ability a) {
  if (a == Known<hoenn::Ability>::UNKNOWN) return "?";
  if (a == hoenn::Ability::None) return "-";
  return std::string(hoenn::display::ABILITY_NAMES[size_t(a)]);
}
inline std::string nature(hoenn::Nature n) {
  if (n == Known<hoenn::Nature>::UNKNOWN) return "?";
  std::string s(hoenn::showdown::detail::NATURE_IDS[size_t(n)]);
  if (!s.empty()) s[0] = char(s[0] - 'a' + 'A');
  return s;
}
inline std::string type(hoenn::Type t) {
  if (t == Known<hoenn::Type>::UNKNOWN) return "?";
  std::string s(hoenn::names::TYPE_IDS[size_t(t)]);
  if (!s.empty()) s[0] = char(s[0] - 'a' + 'A');
  return s;
}
inline std::string types(const hoenn::Type (&t)[2]) {
  return t[0] == t[1] ? type(t[0]) : type(t[0]) + "/" + type(t[1]);
}
inline std::string gender(hoenn::Gender g) {
  switch (g) {
  case hoenn::Gender::Male: return "M";
  case hoenn::Gender::Female: return "F";
  case hoenn::Gender::None: return "-";
  }
  return "?";
}
// "slp3" (the counter in the status byte), "rest2" for Rest's, "tox", ...;
// empty when healthy.
inline std::string status(hoenn::Status s) {
  if (s.asleep()) return fmt(s.self_inflicted() ? "rest%u" : "slp%u", unsigned(s.sleep()));
  if (s.badly_poisoned()) return "tox";
  if (s.poisoned()) return "psn";
  if (s.burned()) return "brn";
  if (s.frozen()) return "frz";
  if (s.paralyzed()) return "par";
  return "";
}
inline const char* weather(hoenn::Weather w) {
  switch (w) {
  case hoenn::Weather::None: return "none";
  case hoenn::Weather::Rain: return "Rain";
  case hoenn::Weather::Sun: return "Sun";
  case hoenn::Weather::Sandstorm: return "Sandstorm";
  case hoenn::Weather::Hail: return "Hail";
  }
  return "?";
}
inline const char* volatile_kind(hoenn::Volatiles::Kind k) {
  using K = hoenn::Volatiles::Kind;
  switch (k) {
  case K::None: return "";
  case K::Rage: return "Rage";
  case K::DestinyBond: return "DestinyBond";
  case K::Grudge: return "Grudge";
  case K::Recharge: return "Recharge";
  case K::Charge: return "Charge";
  case K::OnAir: return "OnAir";
  case K::Underground: return "Underground";
  case K::Underwater: return "Underwater";
  case K::Thrash: return "Thrash";
  case K::Uproar: return "Uproar";
  case K::Rollout: return "Rollout";
  case K::Bide: return "Bide";
  }
  return "?";
}

inline std::string join(const std::vector<std::string>& v) {
  std::string s;
  for (const std::string& x : v) s += (s.empty() ? "" : " ") + x;
  return s;
}

// {"atk+2", "spe-1"}, empty when all 0.
inline std::vector<std::string> boost_list(const hoenn::Boosts& b) {
  std::vector<std::string> out;
  const std::pair<const char*, int8_t> all[] = {{"atk", b.atk}, {"def", b.def}, {"spa", b.spa}, {"spd", b.spd},
                                                {"spe", b.spe}, {"acc", b.acc}, {"eva", b.eva}};
  for (const auto& [n, v] : all) {
    if (v != 0) out.push_back(fmt("%s%+d", n, int(v)));
  }
  return out;
}
inline std::string boosts(const hoenn::Boosts& b) { return join(boost_list(b)); }

// The volatiles that aren't zero, "name" or "name=value".
inline std::vector<std::string> volatile_list(const hoenn::Volatiles& v) {
  std::vector<std::string> s;
  const auto add = [&](const char* n, long x) {
    if (x == 0) return;
    s.push_back(x == 1 && n[0] != '#' ? std::string(n) : fmt("%s=%ld", n[0] == '#' ? n + 1 : n, x));
  };
  const auto add_move = [&](const char* n, hoenn::Move m) {
    if (m == hoenn::Move::None) return;
    s.push_back(std::string(n) + "=" + move(m));
  };
  if (v.kind != hoenn::Volatiles::Kind::None) {
    s.push_back(fmt("%s(lock %u)", volatile_kind(v.kind), unsigned(v.lock)));
  }
  add_move("locked", v.locked_move);
  add_move("choice", v.choice_move);
  add_move("encored", v.encored_move);
  add_move("disabled", v.disabled_move);
  add("#taunt", v.taunt);
  add("#encore_timer", v.encore_timer);
  add("#disable_timer", v.disable_timer);
  add("#wrapped", v.wrapped);
  add_move("wrapped_by", v.wrapped_move);
  add("wrapper_gone", v.wrapper_gone);
  add("#confusion", v.confusion);
  add("#substitute_hp", v.substitute ? v.substitute_hp : 0);
  add("#perish", v.perish_song);
  add("#stall", v.stall);
  add("#protect_uses", v.protect_uses);
  add("#lock_on", v.lock_on);
  add("#first_turn", v.first_turn);
  add("#yawn", v.yawn);
  add("#toxic_counter", v.status_counter);
  add("#stockpile", v.stockpile);
  add("#fury_cutter", v.fury_cutter);
  add("#bide_damage", long(v.bide_damage));
  add("truant", v.truant);
  add("flinched", v.flinched);
  add("infatuated", v.infatuated);
  add("focus_energy", v.focus_energy);
  add("transformed", v.transformed);
  add("trapped", v.escape_prevention);
  add("nightmare", v.nightmare);
  add("cursed", v.cursed);
  add("foresight", v.foresight);
  add("defense_curl", v.defense_curl);
  add("torment", v.torment);
  add("leech_seed", v.leech_seed);
  add("minimized", v.minimized);
  add("charged_up", v.charged_up);
  add("rooted", v.rooted);
  add("imprisoning", v.imprisoned_others);
  add("mud_sport", v.mud_sport);
  add("water_sport", v.water_sport);
  add("flash_fire", v.flash_fire);
  return s;
}
inline std::string volatiles(const hoenn::Volatiles& v) { return join(volatile_list(v)); }

inline std::vector<std::string> condition_list(const hoenn::Side& side) {
  const hoenn::SideConditions& c = side.conditions;
  std::vector<std::string> s;
  const auto add = [&](const char* n, unsigned x) {
    if (x == 0) return;
    s.push_back(fmt("%s=%u", n, x));
  };
  add("spikes", c.spikes);
  add("reflect", c.reflect);
  add("light_screen", c.light_screen);
  add("safeguard", c.safeguard);
  add("mist", c.mist);
  add("wish", c.wish);
  add("wisher", c.wisher);
  add("future_sight", c.future_sight);
  if (c.future_sight) s.back() += " (" + move(side.future_sight_move) + fmt(", user #%u)", unsigned(c.future_user));
  add("knocked_off_mask", side.knocked_off);
  if (side.recycle_item != hoenn::Item::None) s.push_back("recycle=" + item(side.recycle_item));
  return s;
}
inline std::string conditions(const hoenn::Side& side) { return join(condition_list(side)); }

inline std::vector<std::string> duration_list(const hoenn::Durations::Side& d) {
  std::vector<std::string> s;
  const auto add = [&](const char* n, unsigned x) {
    if (x == 0) return;
    s.push_back(fmt("%s=%u", n, x));
  };
  add("confusion", d.confusion);
  add("disable", d.disable);
  add("encore", d.encore);
  add("binding", d.binding);
  add("attacking", d.attacking);
  return s;
}
inline std::string durations(const hoenn::Durations::Side& d) { return join(duration_list(d)); }

struct BattleOptions {
  // Read as a Bookkeeping in this player's view: "?" for unknowns, the
  // other side's HP a percent, untracked fields left out.
  std::optional<hoenn::Player> view;
  // Side names, P1's then P2's.
  std::array<std::string, 2> names{"P1", "P2"};
};

inline std::string battle(const hoenn::Battle& b, const hoenn::Durations& d, const BattleOptions& o = {}) {
  const bool bk = o.view.has_value();
  std::string out = fmt("turn %u, weather %s", unsigned(b.turn), weather(b.field.weather));
  if (b.field.weather != hoenn::Weather::None) {
    out += b.field.permanent ? " (permanent)" : fmt(" (%u turns)", unsigned(b.field.weather_turns));
  }
  out += "\n";
  for (uint8_t si = 0; si < 2; ++si) {
    const hoenn::Player p = hoenn::Player(si);
    const hoenn::Side& side = b.side(p);
    const hoenn::Durations::Side& ds = d.get(p);
    const bool percent = bk && p != *o.view;
    out += fmt("%s", o.names[si].c_str());
    const std::string c = conditions(side);
    if (!c.empty()) out += "  [" + c + "]";
    out += "\n";
    if (side.order[0] != 0 && side.get(1).species != hoenn::Species::None && b.turn > 0) {
      const hoenn::ActivePokemon& a = side.active;
      out += "  active: " + species(a.species) + " (" + types(a.types) + ")  ability " + ability(a.ability);
      const std::string bo = boosts(a.boosts);
      if (!bo.empty()) out += "  " + bo;
      out += "\n";
      const std::string v = volatiles(a.volatiles);
      if (!v.empty()) out += "    volatiles: " + v + "\n";
      const std::string du = durations(ds);
      if (!du.empty()) out += "    durations: " + du + "\n";
      // The active's own moves differ from the party's after Mimic or
      // Transform: then shown.
      const hoenn::Pokemon& pm = side.get(1);
      bool differs = false;
      for (uint8_t m = 0; m < 4; ++m) differs |= a.moves[m].id != pm.moves[m].id;
      if (differs) {
        out += "    moves now:";
        for (const hoenn::MoveSlot& m : a.moves) {
          if (m.id != hoenn::Move::None) out += " " + move(m.id) + fmt(" %u,", unsigned(m.pp));
        }
        out += "\n";
      }
    }
    for (uint8_t i = 0; i < 6; ++i) {
      const hoenn::Pokemon& pm = side.pokemon[i];
      if (pm.species == hoenn::Species::None) continue;
      uint8_t slot = 0;
      while (slot < 6 && side.order[slot] != i + 1) ++slot;
      const bool active = slot == 0 && b.turn > 0;
      std::string line = fmt("  %c#%u %-12s", active ? '*' : ' ', unsigned(i + 1), species(pm.species).c_str());
      if (pm.species == Known<hoenn::Species>::UNKNOWN) {
        out += line + " (not seen)\n";
        continue;
      }
      if (percent) line += fmt(" %3u%%", unsigned(pm.hp));
      else line += fmt(" %3u/%-3u", unsigned(pm.hp), unsigned(pm.stats.hp));
      const std::string st = status(pm.status);
      line += fmt(" %-6s", st.c_str());
      if (pm.status.asleep() && ds.sleep[slot]) line += fmt("(slept %u) ", unsigned(ds.sleep[slot]));
      line += " @ " + item(pm.item);
      if (!bk) {
        line += " | " + ability(pm.ability) + " | " + nature(pm.personality.nature()) +
                fmt(" | %u/%u/%u/%u/%u", unsigned(pm.stats.atk), unsigned(pm.stats.def), unsigned(pm.stats.spa),
                    unsigned(pm.stats.spd), unsigned(pm.stats.spe));
      }
      line += " |";
      for (const hoenn::MoveSlot& m : pm.moves) {
        if (m.id == hoenn::Move::None) continue;
        line += " " + move(m.id);
        if (m.id != Known<hoenn::Move>::UNKNOWN) line += fmt(" %u", unsigned(m.pp));
        line += ",";
      }
      if (line.back() == ',') line.pop_back();
      out += line + "\n";
    }
  }
  return out;
}

} // namespace birch::describe

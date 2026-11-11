// String forms of the coarse model, for reading by eye
// (tools/experiments/model_view.cpp). Nothing here is parsed back. The
// names and the battle's are describe.hpp's.
//
// - known_set(k): one KnownSet.
// - coarse_stats(c, keys): per stat, the hull over the keys still live,
//   how many are, and the species' range; with `keys`, one line per
//   (ability, item) the stat's keys hold, its bounds by nature effect.
//   Def and SpD are products (max HP x the stat); the stat they imply
//   over the species' HP range is shown beside them.
// - fed_this_update(t): the hits and orders fed in the latest update.
// - coarse_tracker(t, bk, keys): one player's coarse model: the hits and
//   orders fed in the latest update, then per foe Pokemon its KnownSet,
//   evidence counts and coarse_stats.
//
// The truth and a model in one view: model/display.hpp.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>

#include "bookkeeping.hpp"
#include "describe.hpp"
#include "model/coarse_tracker.hpp"
#include "model/known.hpp"
#include "model/stats_coarse.hpp"
#include "model/stats_fine.hpp"

namespace birch::describe {

inline const char* stat_name(StatId s) {
  switch (s) {
  case StatId::HP: return "HP";
  case StatId::Atk: return "Atk";
  case StatId::Def: return "Def";
  case StatId::Spe: return "Spe";
  case StatId::SpA: return "SpA";
  case StatId::SpD: return "SpD";
  }
  return "?";
}
inline const char* effect(Effect e) { return e == Effect::Minus ? "-" : e == Effect::Plus ? "+" : "="; }
// "Salamence L100 M @ Choice Band / Intimidate / ? : Earthquake, ?, ?, ?"
inline std::string known_set(const KnownSet& k) {
  if (!k.species.known()) return "(not seen)";
  std::string s = species(k.species.raw);
  if (k.level) s += fmt(" L%u", unsigned(k.level));
  if (k.gender.known()) s += " " + gender(k.gender.raw);
  s += " @ " + item(k.item.raw) + " / " + ability(k.ability.raw) + " / " + nature(k.nature.raw) + " :";
  for (size_t i = 0; i < 4; ++i) s += (i ? ", " : " ") + move(k.moves[i].raw);
  return s;
}

// The key's ability and item, "-" for neither.
inline std::string key_label(const StatKey& k) {
  std::string s;
  if (k.ability != hoenn::Ability::None) s += ability(k.ability);
  if (k.item != hoenn::Item::None) s += (s.empty() ? "" : "+") + item(k.item);
  return s.empty() ? "plain" : s;
}

template <class T> std::string bounds(const Bounds<T>& b) {
  if (b.empty()) return "x";
  if (b.lo == b.hi) return fmt("%llu", (unsigned long long)b.lo);
  return fmt("%llu-%llu", (unsigned long long)b.lo, (unsigned long long)b.hi);
}

inline std::string coarse_stats(const CoarseStats& c, bool keys = false) {
  std::string out;
  const Bounds<uint16_t> hp_range = c.range(StatId::HP, Effect::Neutral);
  out += fmt("    HP     %s  of %u-%u\n", bounds(c.max_hp).c_str(), unsigned(hp_range.lo), unsigned(hp_range.hi));
  const Bounds<uint16_t> hp = c.max_hp.empty() ? hp_range : c.max_hp;
  for (const StatId s : {StatId::Atk, StatId::SpA, StatId::Spe, StatId::Def, StatId::SpD}) {
    const bool product = s == StatId::Def || s == StatId::SpD;
    const Bounds<uint16_t> range{c.range(s, Effect::Minus).lo, c.range(s, Effect::Plus).hi};
    // Hull and counts, and per (ability, item) the bounds by effect.
    Bounds<uint32_t> hull{};
    unsigned live = 0, all = 0;
    std::map<std::pair<hoenn::Ability, hoenn::Item>, std::array<std::string, 3>> rows;
    const auto see = [&](const StatKey& k, Bounds<uint32_t> b) {
      if (k.stat != s) return;
      ++all;
      rows[{k.ability, k.item}][uint8_t(k.effect)] = bounds(b);
      if (b.empty()) return;
      ++live;
      hull = hull.empty() ? b : Bounds<uint32_t>{std::min(hull.lo, b.lo), std::max(hull.hi, b.hi)};
    };
    if (product) {
      for (const auto& [k, b] : c.products) see(k, b);
    } else {
      for (const auto& [k, b] : c.values) see(k, Bounds<uint32_t>{b.lo, b.hi});
    }
    std::string line;
    if (product) {
      line = fmt("    HPx%-3s %s", stat_name(s), bounds(hull).c_str());
      if (!hull.empty()) {
        // The stat over the species' HP range.
        const unsigned lo = std::max<unsigned>(unsigned((hull.lo + hp.hi - 1) / hp.hi), range.lo);
        const unsigned hi = std::min<unsigned>(unsigned(hull.hi / hp.lo), range.hi);
        line += fmt("  (%s %u-%u at HP %u-%u)", stat_name(s), lo, hi, unsigned(hp.lo), unsigned(hp.hi));
      }
      line += fmt("  of %u-%u x %u-%u", unsigned(hp_range.lo), unsigned(hp_range.hi), unsigned(range.lo),
                  unsigned(range.hi));
    } else {
      line = fmt("    %-6s %s  of %u-%u", stat_name(s), bounds(hull).c_str(), unsigned(range.lo), unsigned(range.hi));
    }
    line += fmt("  [%u/%u keys live]", live, all);
    out += line + "\n";
    if (!keys) continue;
    for (const auto& [ai, e] : rows) {
      const StatKey k{s, Effect::Neutral, ai.first, ai.second};
      out += fmt("      %-26s -: %-13s =: %-13s +: %s\n", key_label(k).c_str(), e[0].c_str(), e[1].c_str(),
                 e[2].c_str());
    }
  }
  return out;
}

// A hit the tracker fed, as one line.
inline std::string fed_hit(const CoarseTracker::Fed& f, hoenn::Player us) {
  const bool foe_attacks = f.hit.attacker != us;
  std::string s = fmt("  %s %s%s on %s: ", foe_attacks ? "foe" : "our", move(f.hit.move).c_str(),
                      f.hit.crit ? " (crit)" : "", foe_attacks ? "us" : "foe");
  if (foe_attacks) s += fmt("%u -> %u HP%s", unsigned(f.before), unsigned(f.hit.hp), f.capped ? " (capped)" : "");
  else s += fmt("%u%% -> %u%%", unsigned(f.before), unsigned(f.hit.hp));
  s += fmt("  -> foe #%u's %s", unsigned(f.position),
           foe_attacks ? (f.args.args.physical() ? "Atk" : "SpA") : (f.args.args.physical() ? "HPxDef" : "HPxSpD"));
  if (f.args.item_known) s += ", item known";
  if (f.args.ability_known) s += ", ability known";
  if (f.args.pinch_unsure) s += ", pinch unsure";
  return s;
}

// The hits and orders fed in the latest update, one per line; empty if
// none.
inline std::string fed_this_update(const CoarseTracker& t) {
  std::string out;
  if (!t.last.empty() || !t.last_orders.empty()) {
    out += "  fed this update:\n";
    for (const CoarseTracker::Fed& f : t.last) out += fed_hit(f, t.us) + "\n";
    static constexpr const char* KINDS[] = {"moves", "replacements", "residuals", "weather"};
    for (const SpeedOrder& e : t.last_orders) {
      out += fmt("  order (%s): %s first\n", KINDS[uint8_t(e.kind)], e.first == t.us ? "we" : "foe");
    }
  }
  return out;
}

inline std::string coarse_tracker(const CoarseTracker& t, const Bookkeeping& bk, bool keys = false) {
  std::string out = fed_this_update(t);
  const hoenn::Player them = hoenn::foe(t.us);
  for (uint8_t i = 0; i < 6; ++i) {
    const KnownSet& k = bk.sets[uint8_t(them)][i];
    if (!k.species.known()) continue;
    const uint8_t pos = uint8_t(i + 1);
    out += fmt("  foe #%u ", unsigned(pos)) + known_set(k) + "\n";
    const auto it = t.foes.find(pos);
    if (it == t.foes.end()) {
      out += "    (no evidence yet)\n";
      continue;
    }
    const auto& n = t.fed.at(pos);
    out += fmt("    fed: Atk %u SpA %u Def %u SpD %u Spe %u\n", n[0], n[1], n[2], n[3], n[4]);
    out += coarse_stats(it->second, keys);
  }
  return out;
}

} // namespace birch::describe

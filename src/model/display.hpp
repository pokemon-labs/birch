// The true battle as one player's model sees it, for reading by eye
// (tools/experiments/model_view.cpp). Nothing here is parsed back.
//
// display(truth, durations, teams, p, numbers, bk, tracker, paint, rule):
// every
// field of the true Battle + Durations, painted by what player p's model
// holds:
//
//   blue    the model has it: p's Bookkeeping holds this value (on our own
//           side that is what the log has shown, which the foe has seen
//           too, but HP, which they see as a percent)
//   plain   hidden from the model: shown from the truth
//   red     the truth falls outside the model's bounds (a soundness bug)
//
// Comparisons are per token: a volatile, condition, duration or boost is
// blue when the Bookkeeping's state prints the same token. A move is blue
// once revealed, its PP (shown only when spent) when the Bookkeeping's
// count agrees. The item is the one held now, with the starting item after
// it if they differ.
//
// Stats, per seen foe Pokemon: six bars (HP, Atk, Def / SpA, SpD, Spe),
// each over the species' range (every nature, t 0-94), the true value in
// the header and the model's bounds (the hull over every key still live)
// as labels under the cells of their min and max:
//
//   ·  outside every live key's bounds (ruled out; gray)
//   ▒  inside some live key's bounds, not the true key's (steel blue)
//   █  inside the true key's bounds (the true nature, ability and item;
//      bright blue)
//   █  the true value (gold; ┃ without color; red, with the header's
//      value, when outside the true key's bounds)
//
// The model bounds max HP, HP x Def and HP x SpD, not Def and SpD alone.
// Def is shown as what its product implies over max HP's bounds, and HP as
// those bounds met with what both products imply over each stat's range:
// honest but looser than the products. An empty hull (every key ruled out) is a red MISS.
//
// `rule` (stats_coarse.hpp's SpreadRule) narrows the stats shown (the
// stored bounds are under none()); per Pokémon, when no spread fits it, the
// next weaker level that fits (CoarseStats::strongest), with a red line
// saying so.
//
// Foe Pokemon are listed by true party position; the view numbers them by
// first appearance, which `numbers` (protocol::View's) maps.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "bookkeeping.hpp"
#include "describe.hpp"
#include "helpers.hpp"
#include "model/coarse_tracker.hpp"
#include "model/describe_model.hpp"
#include "model/stats_coarse.hpp"
#include "model/stats_fine.hpp"

namespace birch::describe {

struct Paint {
  bool on = true;
  std::string wrap(const char* code, const std::string& s) const {
    return on && !s.empty() ? std::string("\x1b[") + code + "m" + s + "\x1b[0m" : s;
  }
  std::string blue(const std::string& s) const { return wrap("94", s); }
  std::string red(const std::string& s) const { return wrap("1;91", s); }
  std::string dim(const std::string& s) const { return wrap("2", s); }
  std::string bold(const std::string& s) const { return wrap("1", s); }
  // The stat bars' own colors (256-color), far apart so the kinds read at a
  // glance: gold truth (not bold: a bold block can draw narrower, leaving
  // a gap), bright blue true key, steel blue other keys, gray
  // ruled out.
  std::string gold(const std::string& s) const { return wrap("38;5;220", s); }
  std::string key_blue(const std::string& s) const { return wrap("38;5;45", s); }
  std::string other_blue(const std::string& s) const { return wrap("38;5;67", s); }
  std::string gray(const std::string& s) const { return wrap("38;5;238", s); }
  std::string known(bool k, const std::string& s) const { return k ? blue(s) : s; }
};

// `s` padded to `n` columns (UTF-8 aware for the bar's characters) after
// painting.
inline std::string pad(const std::string& painted, size_t visible, size_t n) {
  return visible >= n ? painted : painted + std::string(n - visible, ' ');
}

// Each token of `truth`, blue when `model` has the same token.
inline std::string tokens(const std::vector<std::string>& truth, const std::vector<std::string>& model,
                          const Paint& paint) {
  const std::set<std::string> m(model.begin(), model.end());
  std::string s;
  for (const std::string& t : truth) s += (s.empty() ? "" : " ") + paint.known(m.count(t) > 0, t);
  return s;
}

inline std::string legend(const Paint& paint) {
  return "legend: " + paint.blue("blue") + " the model has it, plain hidden, " + paint.red("red") +
         " truth outside the model's bounds;\n        stat bars over the species' range: " + paint.gray("·") +
         " ruled out, " + paint.other_blue("▒") + " possible under some key, " + paint.key_blue("█") +
         " the true key, " + paint.gold("█") + " the " + paint.gold("truth") +
         ", labels the bounds' min and max;\n        HP, Def and SpD are bounded from the HP x Def and HP x SpD "
         "products\n";
}

namespace detail_revealed {

constexpr unsigned BAR = 24, COL = 30;

struct StatView {
  const char* name;
  unsigned truth;
  Bounds<uint32_t> range, hull, key; // in stat units
  bool sound;                        // the truth is in the true key's bounds
};

inline Bounds<uint32_t> widen(Bounds<uint32_t> a, Bounds<uint32_t> b) {
  if (a.empty()) return b;
  if (b.empty()) return a;
  return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
}
inline Bounds<uint32_t> meet(Bounds<uint32_t> a, Bounds<uint32_t> b) {
  if (a.empty() || b.empty()) return {};
  a &= b;
  return a;
}
// From x * y in `product` and y in `y`: x's bounds, within `x`.
inline Bounds<uint32_t> divide(Bounds<uint32_t> product, Bounds<uint32_t> y, Bounds<uint32_t> x) {
  if (product.empty()) return {};
  return meet({(product.lo + y.hi - 1) / y.hi, product.hi / y.lo}, x);
}

// The six stats as one foe Pokemon's coarse model bounds them. HP, Def and
// SpD come from the products and max HP's bounds: Def from HP x Def over
// max HP's bounds, HP from both products over each stat's range (by the
// key's nature effect), met with max HP's bounds.
inline std::array<StatView, 6> views(const CoarseStats& c, const hoenn::Pokemon& tp,
                                     const hoenn::helpers::Pokemon& set) {
  const World w{set.nature, set.ability, set.item};
  const auto u32 = [](Bounds<uint16_t> b) { return Bounds<uint32_t>{b.lo, b.hi}; };
  const Bounds<uint32_t> hp_range = u32(c.range(StatId::HP, Effect::Neutral));
  // Max HP's bounds (the range if empty, so as never to divide by 0: its
  // products are empty then too).
  const Bounds<uint32_t> hp = c.max_hp.empty() ? hp_range : u32(c.max_hp);
  const auto truth = [&](StatId s) -> unsigned {
    switch (s) {
    case StatId::Atk: return tp.stats.atk;
    case StatId::Def: return tp.stats.def;
    case StatId::SpA: return tp.stats.spa;
    case StatId::SpD: return tp.stats.spd;
    case StatId::Spe: return tp.stats.spe;
    default: return tp.stats.hp;
    }
  };
  const auto full = [&](StatId s) {
    return Bounds<uint32_t>{c.range(s, Effect::Minus).lo, c.range(s, Effect::Plus).hi};
  };
  std::array<StatView, 6> out{};
  Bounds<uint32_t> hp_hull{hp}, hp_key{hp};
  bool hp_sound = c.max_hp.contains(tp.stats.hp);
  for (const StatId s : {StatId::Atk, StatId::Def, StatId::SpA, StatId::SpD, StatId::Spe}) {
    StatView v{stat_name(s), truth(s), full(s), {}, {}, true};
    const StatKey tk = key(s, w, set.species);
    if (s == StatId::Def || s == StatId::SpD) {
      Bounds<uint32_t> hp_from{};
      for (const auto& [k, b] : c.products) {
        if (k.stat != s) continue;
        const Bounds<uint32_t> r = u32(c.range(s, k.effect));
        v.hull = widen(v.hull, divide(b, hp, r));
        hp_from = widen(hp_from, divide(b, r, hp));
      }
      const Bounds<uint32_t> kp = c.product(tk), r = u32(c.range(s, tk.effect));
      v.key = divide(kp, hp, r);
      v.sound = kp.contains(tp.stats.hp * v.truth);
      hp_hull = meet(hp_hull, hp_from);
      hp_key = meet(hp_key, divide(kp, r, hp));
      hp_sound &= v.sound;
    } else {
      for (const auto& [k, b] : c.values) {
        if (k.stat == s) v.hull = widen(v.hull, u32(b));
      }
      v.key = u32(c.value(tk));
      v.sound = v.key.contains(v.truth);
    }
    const uint8_t at = s == StatId::Atk ? 1 : s == StatId::Def ? 2 : s == StatId::SpA ? 3 : s == StatId::SpD ? 4 : 5;
    out[at] = v;
  }
  if (c.max_hp.empty()) hp_hull = hp_key = {};
  out[0] = {"HP", tp.stats.hp, hp_range, hp_hull, hp_key, hp_sound};
  return out;
}

// The bar's cell holding value v.
inline unsigned cell(const StatView& v, uint32_t x) {
  const uint32_t n = v.range.hi - v.range.lo + 1;
  if (x <= v.range.lo) return 0;
  return std::min<unsigned>(BAR - 1, unsigned(uint64_t(x - v.range.lo) * BAR / n));
}

// Three lines, COL columns each: "Atk 247", the bar, and the bounds' min
// and max under their cells.
inline std::array<std::string, 3> render(const StatView& v, const Paint& paint) {
  std::array<std::string, 3> out;
  const std::string value = fmt("%u", v.truth);
  out[0] = pad(std::string(v.name) + " " + (v.sound ? paint.gold(value) : paint.red(value)),
               std::string(v.name).size() + 1 + value.size(), COL);

  const bool none = v.hull.empty();
  const uint32_t n = v.range.hi - v.range.lo + 1;
  std::string bar, run;
  char kind = 0;
  const auto flush = [&] {
    if (run.empty()) return;
    bar += kind == 't'   ? (v.sound ? paint.gold(run) : paint.red(run))
           : kind == 'x' ? paint.red(run)
           : kind == '.' ? paint.gray(run)
           : kind == 'k' ? paint.key_blue(run)
                         : paint.other_blue(run);
    run.clear();
  };
  const unsigned tc = cell(v, v.truth);
  for (unsigned c = 0; c < BAR; ++c) {
    const uint32_t a = v.range.lo + uint32_t(uint64_t(c) * n / BAR);
    const uint32_t b = std::max(a, v.range.lo + uint32_t(uint64_t(c + 1) * n / BAR) - 1);
    const auto overlaps = [&](Bounds<uint32_t> x) { return !x.empty() && x.lo <= b && a <= x.hi; };
    const char k = c == tc ? 't' : none ? 'x' : overlaps(v.key) ? 'k' : overlaps(v.hull) ? 'h' : '.';
    if (k != kind) flush();
    kind = k;
    run += k == 't' ? (paint.on ? "█" : "┃") : k == 'k' ? "█" : k == 'h' ? "▒" : "·";
  }
  flush();
  out[1] = "▕" + bar + "▏" + std::string(COL - BAR - 2, ' ');

  // Labels: the min starting under its cell, the max ending under its
  // own; "lo-hi" centered when they'd touch.
  std::string labels(COL, ' ');
  const auto put = [&](size_t at, const std::string& t) {
    at = std::min(at, COL - t.size());
    labels.replace(at, t.size(), t);
  };
  if (none) {
    out[2] = pad(paint.red(" MISS: every key ruled out"), 26, COL);
    return out;
  }
  const std::string lo = fmt("%u", v.hull.lo), hi = fmt("%u", v.hull.hi);
  const size_t lo_at = 1 + cell(v, v.hull.lo), hi_end = 2 + cell(v, v.hull.hi);
  if (v.hull.lo == v.hull.hi) put(lo_at > lo.size() / 2 ? lo_at - lo.size() / 2 : 0, lo);
  else if (hi_end >= hi.size() && lo_at + lo.size() < hi_end - hi.size()) {
    put(lo_at, lo);
    put(hi_end - hi.size(), hi);
  } else {
    const std::string both = lo + "-" + hi;
    const size_t mid = (lo_at + hi_end) / 2;
    put(mid > both.size() / 2 ? mid - both.size() / 2 : 0, both);
  }
  out[2] = labels;
  return out;
}

// One foe Pokemon's six stats, three to a row.
inline std::string stats(const CoarseStats& c, const hoenn::Pokemon& tp, const hoenn::helpers::Pokemon& set,
                         const Paint& paint) {
  const std::array<StatView, 6> vs = views(c, tp, set);
  std::string out;
  for (size_t row = 0; row < 2; ++row) {
    std::array<std::string, 3> lines;
    for (size_t i = 0; i < 3; ++i) {
      const std::array<std::string, 3> r = render(vs[row * 3 + i], paint);
      for (size_t l = 0; l < 3; ++l) lines[l] += r[l];
    }
    for (std::string& l : lines) {
      while (!l.empty() && l.back() == ' ') l.pop_back();
      out += "      " + l + "\n";
    }
  }
  return out;
}

} // namespace detail_revealed

inline std::string display(const hoenn::Battle& truth, const hoenn::Durations& dur,
                            std::array<std::span<const hoenn::helpers::Pokemon>, 2> teams, hoenn::Player p,
                            const std::array<uint8_t, 6>& numbers, const Bookkeeping& bk,
                            const CoarseTracker& tracker, const Paint& paint,
                            SpreadRule rule = SpreadRule::none()) {
  std::string out = fmt("turn %u", unsigned(truth.turn));
  if (truth.field.weather != hoenn::Weather::None) {
    const bool wk = bk.battle.field.weather == truth.field.weather;
    std::string w = weather(truth.field.weather);
    out += ", " + paint.known(wk, w) +
           (truth.field.permanent ? paint.known(wk && bk.battle.field.permanent, " (permanent)")
                                  : paint.known(wk && bk.battle.field.weather_turns == truth.field.weather_turns,
                                                fmt(" (%u turns)", unsigned(truth.field.weather_turns))));
  }
  out += "\n";

  for (const hoenn::Player sp : {p, hoenn::foe(p)}) {
    const bool ours = sp == p;
    const hoenn::Side& side = truth.side(sp);
    const hoenn::Side& mside = bk.battle.side(sp);
    out += paint.bold(fmt("P%u (%s)", unsigned(sp) + 1, ours ? "us" : "foe"));
    const std::string c = tokens(condition_list(side), condition_list(mside), paint);
    if (!c.empty()) out += "  [" + c + "]";
    out += "\n";

    // The truth's party position i is the model's index m(i), or 6 when
    // the model hasn't seen it.
    const auto m = [&](uint8_t i) -> uint8_t {
      if (ours) return i;
      return numbers[i] ? uint8_t(numbers[i] - 1) : uint8_t(6);
    };

    const bool started = truth.turn > 0 && side.order[0] != 0;
    if (started) {
      const hoenn::ActivePokemon& a = side.active;
      const hoenn::ActivePokemon& ma = mside.active;
      std::string line = "  active " + paint.blue(species(a.species)) + " " + paint.blue(types(a.types)) + "  " +
                         paint.known(ma.ability == a.ability, ability(a.ability));
      const std::string bo = tokens(boost_list(a.boosts), boost_list(ma.boosts), paint);
      if (!bo.empty()) line += "  " + bo;
      const std::string v = tokens(volatile_list(a.volatiles), volatile_list(ma.volatiles), paint);
      if (!v.empty()) line += "  | " + v;
      const std::string du = tokens(duration_list(dur.get(sp)), duration_list(bk.durations.get(sp)), paint);
      if (!du.empty()) line += "  | " + du;
      out += line + "\n";
    }

    for (uint8_t i = 0; i < 6; ++i) {
      const hoenn::Pokemon& pm = side.pokemon[i];
      if (pm.species == hoenn::Species::None) continue;
      const uint8_t mi = m(i);
      const bool seen = mi < 6 && bk.sets[uint8_t(sp)][mi].species.known();
      const KnownSet empty{};
      const KnownSet& ks = seen ? bk.sets[uint8_t(sp)][mi] : empty;
      const hoenn::Pokemon* mp = seen ? &mside.pokemon[mi] : nullptr;
      const hoenn::helpers::Pokemon& set = teams[uint8_t(sp)][i];
      const bool active = started && side.order[0] == i + 1;

      // Line 1: species, HP, status, item, ability, nature.
      const std::string sp_name = species(pm.species);
      std::string line = fmt("  %s#%u ", active ? "*" : " ", unsigned(i + 1));
      line += pad(paint.known(seen, sp_name), sp_name.size(), 11);
      std::string hp;
      size_t hp_vis;
      if (ours) {
        hp = fmt("%u/%u", unsigned(pm.hp), unsigned(pm.stats.hp));
        hp_vis = hp.size();
        hp = paint.known(seen, hp);
      } else {
        const unsigned pct = pm.hp == 0 ? 0 : std::max(1u, unsigned(pm.hp) * 100u / pm.stats.hp);
        const std::string a = fmt("%u%%", seen ? unsigned(mp->hp) : pct);
        const std::string b = fmt(" %u/%u", unsigned(pm.hp), unsigned(pm.stats.hp));
        hp = paint.known(seen, a) + b;
        hp_vis = a.size() + b.size();
      }
      line += " " + pad(hp, hp_vis, 12);
      const std::string st = status(pm.status);
      if (!st.empty()) {
        // The sleep counter is never public.
        const bool sk = mp && mp->status.asleep() == pm.status.asleep() && status(mp->status) == st;
        std::string painted;
        if (pm.status.asleep()) {
          const size_t d = st.find_first_of("0123456789");
          painted = paint.known(mp && mp->status.asleep(), st.substr(0, d)) + st.substr(d);
        } else painted = paint.known(sk, st);
        line += pad(painted, st.size(), 6);
      } else line += std::string(6, ' ');
      const bool item_now = mp && mp->item == pm.item;
      line += " @ " + paint.known(item_now, item(pm.item));
      if (set.item != pm.item) line += " (was " + paint.known(ks.item.known(), item(set.item)) + ")";
      line += "  " + paint.known(ks.ability.known(), ability(pm.ability));
      line += "  " + paint.known(ks.nature.known(), nature(pm.personality.nature()));
      out += line + "\n";

      // Line 2: moves, then our own stats.
      line = "      ";
      bool first = true;
      for (const hoenn::MoveSlot& ms : pm.moves) {
        if (ms.id == hoenn::Move::None) continue;
        const bool mk = std::find(ks.moves.begin(), ks.moves.end(), Known<hoenn::Move>(ms.id)) != ks.moves.end();
        std::string name = paint.known(mk, move(ms.id));
        // Hidden Power's type: known once the typed move is; the move is
        // known untyped before that.
        if (hoenn::get(ms.id).effect == hoenn::Effect::HiddenPower && ms.id != hoenn::Move::HiddenPower) {
          const bool untyped = std::find(ks.moves.begin(), ks.moves.end(), Known<hoenn::Move>(hoenn::Move::HiddenPower)) !=
                               ks.moves.end();
          name = paint.known(mk || untyped, move(ms.id)) + " " + paint.known(mk, type(hoenn::get(ms.id).type));
        }
        line += (first ? "" : paint.dim(" · ")) + name;
        first = false;
        const uint8_t max = hoenn::max_pp(ms.id);
        if (ms.pp < max) {
          bool pk = false;
          if (mp) {
            for (const hoenn::MoveSlot& x : mp->moves) pk |= x.id == ms.id && x.pp == ms.pp;
          }
          line += " " + paint.known(pk, fmt("%u/%u", unsigned(ms.pp), unsigned(max)));
        }
      }
      if (ours) {
        line += (fmt("    %u/%u/%u/%u/%u", unsigned(pm.stats.atk), unsigned(pm.stats.def),
                              unsigned(pm.stats.spa), unsigned(pm.stats.spd), unsigned(pm.stats.spe)));
      }
      out += line + "\n";

      if (!ours && seen) {
        // No evidence yet: the species' full ranges. Under `rule` when one
        // fits, else the stored (none()) bounds, said.
        const auto it = tracker.foes.find(uint8_t(mi + 1));
        const CoarseStats stored =
            it == tracker.foes.end() ? CoarseStats(pm.species, pm.level, tracker.format) : it->second;
        const auto [assumed, used] = stored.strongest(rule);
        if (!(used == rule)) {
          out += "      " + paint.red(fmt("no spread fits %s: under %s", rule.name(), used.name())) + "\n";
        }
        out += detail_revealed::stats(assumed, pm, set, paint);
      }
    }
  }
  return out;
}

} // namespace birch::describe

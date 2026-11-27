// Showdown's text protocol -> hoenn's binary protocol log (protocol.hpp): the
// inverse of format.hpp's Formatter, so the tracker reads one input whether
// the battle came from the engine or from Showdown.
//
// It reads either of the Formatter's streams. The omniscient raw log: a
// |split|pN triplet is taken by its exact (second) line. A player's stream
// (Stream::View, what Showdown sends that player): no triplets, the other
// side's HP as HP/100, and it parses into that player's view(p) bytes
// (view.hpp), given names that number the other side as the view does. A
// line not in a triplet is read as it is.
//
// Pokémon are named by `names` (format::Names), held by reference, so on the
// ladder the caller fills in the other side's nicknames as they appear
// (tests/cpp/check_text_parser.cpp does it from the view's numbers).
//
// What the text doesn't carry is rebuilt where the parser can know it:
//
// - The ArgTypes that only amend the last |move| line (LastStill, LastMiss,
//   LastNoTarget) come back from its [still], [miss] and [notarget], each
//   placed before the line that set it: [miss] before the next -miss,
//   [notarget] before -notarget, [still] before the next -fail or cant, or
//   around -prepare (before it on a charging turn, after it when -anim
//   follows: Solar Beam in sun). One left over goes right after its line.
//   A -miss in an update with no move line had its [miss] go nowhere (a
//   future attack's), so it gets one. A future attack's -miss (after its
//   -end) always has one; Perish Song's own -miss never does.
// - A target that [still] blanked or [notarget] made null: the user when
//   the move aims at it (aims_at_user, with the types the parser tracks),
//   else the foe's active Pokémon.
// - "0 fnt" has no max HP or status: the last ones shown for that Pokémon
//   (by HP lines, -status, -curestatus and -cureteam), none where the engine faints
//   the Pokémon before writing the damage (residuals, abilities, a Ghost's
//   Curse).
//
// And what it can't, so a round trip differs there:
//
// - The sleep counter and the Rest flag: "slp" is Status::slp(1), as the
//   view writes it.
// - A typed Hidden Power's move ID: "Hidden Power" is Move::HiddenPower.
// - Mail, whose name is empty as Other's: "" is Other.
// - A [still] or [notarget] with no move line to amend in its update, or a
//   [still] that erased an -anim line.
//
// Text it can't read (a line it doesn't know, an unknown name or nickname, a
// malformed field) throws ParseError, so a ladder client can give up on one
// battle without crashing.

#pragma once

#include <array>
#include <cassert>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "data.hpp"
#include "data/display.hpp"
#include "format.hpp"
#include "mechanics.hpp"
#include "protocol.hpp"

namespace birch {

using hoenn::protocol::ArgType;

struct ParseError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class TextParser {
 public:
  // `names` must give each Pokémon of a side a distinct nickname.
  explicit TextParser(const hoenn::format::Names& names) : names_(names) { tables(); }

  // One update's lines -> its bytes, ending with None.
  std::vector<uint8_t> parse(const std::vector<std::string>& lines) {
    std::vector<std::string_view> ls;
    for (size_t i = 0; i < lines.size(); i++) {
      if (lines[i].starts_with("|split|")) {
        if (i + 2 >= lines.size()) throw ParseError("a |split| with no lines after it");
        ls.push_back(lines[i + 1]);
        i += 2;
      } else {
        ls.push_back(lines[i]);
      }
    }
    out_.clear();
    move_at_ = NONE;
    last_move_ = hoenn::Move::None;
    future_ = false;
    still_ = miss_ = notarget_ = 0;
    for (size_t i = 0; i < ls.size(); i++) {
      const std::string_view next = i + 1 < ls.size() ? ls[i + 1] : std::string_view();
      try {
        line(split(ls[i]), next);
      } catch (const ParseError& e) {
        throw ParseError(std::string(e.what()) + " in \"" + std::string(ls[i]) + "\"");
      }
    }
    flush();
    b(uint8_t(ArgType::None));
    return out_;
  }

 private:
  static constexpr size_t NONE = SIZE_MAX;

  // A line's '|'-separated fields; a field past the end throws.
  struct Parts : std::vector<std::string_view> {
    const std::string_view& operator[](size_t i) const {
      if (i >= size()) throw ParseError("a field missing");
      return data()[i];
    }
  };

  const hoenn::format::Names& names_;
  std::vector<uint8_t> out_;

  // The last |move| or -anim line: where its bytes end, and the amendments
  // its text shows that are still to be placed.
  size_t move_at_ = NONE;
  uint8_t still_ = 0, miss_ = 0, notarget_ = 0;
  hoenn::Move last_move_ = hoenn::Move::None;
  std::string last_source_;
  bool future_ = false; // the last line was a future attack's -end

  // Per side: the active party position, its types, and per position the
  // last max HP and status shown.
  uint8_t active_[2] = {};
  hoenn::Type types_[2][2] = {};
  uint16_t max_hp_[2][6] = {};
  uint8_t status_[2][6] = {};
  // A Ghost's Curse's user, until the damage it takes next.
  hoenn::ID curser_ = hoenn::protocol::NO_ID;

  std::map<std::string, uint16_t, std::less<>> species_, moves_, move_ids_, abilities_, items_,
      types_by_name_;
  // Fixed forms, by the line's text after the ident (or after the side for
  // the side conditions): the enum value.
  std::map<std::string, uint8_t, std::less<>> activate_, start_, end_, single_turn_,
      single_move_, cant_, fail_, side_, damage_, heal_, cure_;

  // --- Output.

  void b(uint8_t x) { out_.push_back(x); }
  void u16(uint16_t v) {
    uint8_t bytes[2];
    std::memcpy(bytes, &v, 2);
    b(bytes[0]);
    b(bytes[1]);
  }
  void t(ArgType a) { b(uint8_t(a)); }
  void id(hoenn::ID x) { b(x.bits); }
  void move(hoenn::Move m) { u16(uint16_t(m)); }

  // Places the amendments left on the last move line right after it.
  void flush() {
    if (move_at_ == NONE) return;
    std::vector<uint8_t> a;
    for (; still_; still_--) a.push_back(uint8_t(ArgType::LastStill));
    for (; miss_; miss_--) a.push_back(uint8_t(ArgType::LastMiss));
    for (; notarget_; notarget_--) a.push_back(uint8_t(ArgType::LastNoTarget));
    out_.insert(out_.begin() + std::ptrdiff_t(move_at_), a.begin(), a.end());
  }

  // --- Reading.

  static void need(bool ok, const std::string& what) {
    if (!ok) throw ParseError(what);
  }

  static Parts split(std::string_view s) {
    Parts p;
    size_t start = 0;
    while (true) {
      const size_t bar = s.find('|', start);
      if (bar == std::string_view::npos) {
        p.push_back(s.substr(start));
        return p;
      }
      p.push_back(s.substr(start, bar - start));
      start = bar + 1;
    }
  }

  // The parts from `i` on, joined by '|'.
  static std::string join(const Parts& p, size_t i) {
    std::string s;
    for (; i < p.size(); i++) {
      s += p[i];
      if (i + 1 < p.size()) s += '|';
    }
    return s;
  }

  std::string_view after(std::string_view s, std::string_view prefix) const {
    need(s.starts_with(prefix), "expected \"" + std::string(prefix) + "\"");
    return s.substr(prefix.size());
  }

  template <typename Map> uint16_t find(const Map& m, std::string_view k) const {
    const auto it = m.find(k);
    need(it != m.end(), "unknown name \"" + std::string(k) + "\"");
    return it->second;
  }

  hoenn::Move move_named(std::string_view s) const { return hoenn::Move(find(moves_, s)); }
  hoenn::Ability ability_named(std::string_view s) const { return hoenn::Ability(find(abilities_, s)); }
  // An empty name is Other: the formatter prints Mail and Other alike.
  uint8_t item_named(std::string_view s) const {
    return s.empty() ? uint8_t(hoenn::Item::Other) : uint8_t(find(items_, s));
  }

  struct Ident {
    hoenn::ID id;
    bool bench;
  };

  // "p1a: NICK" (active) or "p1: NICK" (benched).
  Ident ident(std::string_view s) const {
    const size_t colon = s.find(": ");
    need(s.size() > 4 && s[0] == 'p' && (s[1] == '1' || s[1] == '2') &&
             (colon == 2 || colon == 3),
         "bad ident \"" + std::string(s) + "\"");
    const hoenn::Player p = s[1] == '1' ? hoenn::Player::P1 : hoenn::Player::P2;
    const std::string_view nick = s.substr(colon + 2);
    for (uint8_t i = 0; i < 6; i++) {
      if (names_.nickname[uint8_t(p)][i] == nick) return {hoenn::ID::init(p, uint8_t(i + 1)), colon == 2};
    }
    need(false, "unknown nickname \"" + std::string(nick) + "\"");
    return {hoenn::protocol::NO_ID, false};
  }
  hoenn::ID of(std::string_view s) const { return ident(after(s, "[of] ")).id; }

  uint8_t status_bits(std::string_view s) const {
    if (s == "slp") return hoenn::Status::slp(1).bits;
    if (s == "tox") return hoenn::Status::TOX;
    if (s == "psn") return hoenn::Status::PSN;
    if (s == "brn") return hoenn::Status::BRN;
    if (s == "frz") return hoenn::Status::FRZ;
    if (s == "par") return hoenn::Status::PAR;
    need(s.empty(), "unknown status \"" + std::string(s) + "\"");
    return 0;
  }

  // "HP/MAX[ STATUS]" or "0 fnt", for the Pokémon `x`: writes HP, max, status.
  void hp(hoenn::ID x, std::string_view s, bool cleared = false) {
    uint16_t& max = max_hp_[uint8_t(x.player())][x.position() - 1];
    uint8_t& st = status_[uint8_t(x.player())][x.position() - 1];
    if (s == "0 fnt") {
      u16(0);
      u16(max);
      b(cleared ? st = 0 : st);
      return;
    }
    const size_t slash = s.find('/'), space = s.find(' ');
    need(slash != std::string_view::npos, "bad HP \"" + std::string(s) + "\"");
    const uint16_t h = number(s.substr(0, slash));
    max = number(s.substr(slash + 1, space == std::string_view::npos ? space : space - slash - 1));
    st = space == std::string_view::npos ? 0 : status_bits(s.substr(space + 1));
    u16(h);
    u16(max);
    b(st);
  }

  uint16_t number(std::string_view s) const {
    uint32_t n = 0;
    need(!s.empty() && s.size() <= 5, "bad number \"" + std::string(s) + "\"");
    for (const char c : s) {
      need(c >= '0' && c <= '9', "bad number \"" + std::string(s) + "\"");
      n = n * 10 + uint32_t(c - '0');
    }
    return uint16_t(n);
  }

  hoenn::Player side_of(std::string_view s) const { return s.starts_with("p1") ? hoenn::Player::P1 : hoenn::Player::P2; }

  // --- The fixed forms, from the formatter itself.

  // The formatter's line for `bytes` (one message), from its `bars`-th '|' on.
  std::string formatted(std::vector<uint8_t> bytes, int bars) const {
    bytes.push_back(uint8_t(ArgType::None));
    std::vector<std::string> out = hoenn::format::Formatter(names_).format(bytes);
    const std::string& s = out.size() == 3 ? out[1] : out[0];
    size_t at = 0;
    for (int i = 0; i < bars; i++) at = s.find('|', at) + 1;
    return s.substr(at);
  }

  template <typename E>
  void fixed(std::map<std::string, uint8_t, std::less<>>& m, ArgType a, std::initializer_list<E> es,
             std::vector<uint8_t> extra = {}, int bars = 3) {
    const uint8_t x = hoenn::ID::init(hoenn::Player::P1, 1).bits;
    for (const E e : es) {
      std::vector<uint8_t> bytes = {uint8_t(a), x};
      if (a == ArgType::SideStart || a == ArgType::SideEnd) bytes.pop_back(), bytes.push_back(0);
      if (a == ArgType::Damage || a == ArgType::Heal) {
        bytes.insert(bytes.end(), {1, 0, 1, 0, 0});
      }
      if (a == ArgType::CureStatus) bytes.push_back(hoenn::Status::PAR);
      bytes.push_back(uint8_t(e));
      bytes.insert(bytes.end(), extra.begin(), extra.end());
      const auto [it, fresh] = m.emplace(formatted(bytes, bars), uint8_t(e));
      assert(fresh && "two forms print alike");
      (void)it;
    }
  }

  void tables() {
    for (uint16_t i = 1; i < hoenn::SPECIES; i++) species_.emplace(hoenn::display::SPECIES_NAMES[i], i);
    // The first of a name: "Hidden Power" is the untyped one.
    for (uint16_t i = 1; i < hoenn::MOVES; i++) {
      moves_.emplace(hoenn::display::MOVE_NAMES[i], i);
      std::string idn;
      for (const char c : hoenn::display::MOVE_NAMES[i]) {
        if (std::isalnum(static_cast<unsigned char>(c))) idn += char(std::tolower(static_cast<unsigned char>(c)));
      }
      move_ids_.emplace(idn, i);
    }
    for (uint16_t i = 1; i < hoenn::ABILITIES; i++) abilities_.emplace(hoenn::display::ABILITY_NAMES[i], i);
    for (uint16_t i = 1; i < hoenn::ITEMS; i++) {
      if (!hoenn::display::ITEM_NAMES[i].empty()) items_.emplace(hoenn::display::ITEM_NAMES[i], i);
    }
    static constexpr const char* TYPE_NAMES[hoenn::TYPES] = {
        "Normal", "Fighting", "Flying", "Poison", "Ground",   "Rock",    "Bug",  "Ghost",  "Steel",
        "???",    "Fire",     "Water",  "Grass",  "Electric", "Psychic", "Ice",  "Dragon", "Dark"};
    for (uint8_t i = 0; i < hoenn::TYPES; i++) types_by_name_.emplace(TYPE_NAMES[i], i);

    using A = hoenn::protocol::Activate;
    fixed(activate_, ArgType::Activate,
          {A::Protect, A::Safeguard, A::Mist, A::SuctionCups, A::Ingrain, A::HealBell,
           A::SubstituteDamage, A::Confusion, A::Trapped, A::FocusBand, A::DestinyBond, A::Endure,
           A::Pursuit, A::Bide});
    using S = hoenn::protocol::Start;
    fixed(start_, ArgType::Start,
          {S::Confusion, S::ConfusionFatigue, S::Substitute, S::LeechSeed, S::Nightmare, S::Encore,
           S::Taunt, S::Torment, S::Foresight, S::Imprison, S::Ingrain, S::MudSport, S::WaterSport,
           S::Charge, S::Uproar, S::UproarUpkeep, S::Bide, S::FlashFire, S::FocusEnergy,
           S::FutureSight, S::DoomDesire, S::PerishSilent, S::Attract});
    using E = hoenn::protocol::End;
    fixed(end_, ArgType::End,
          {E::Confusion, E::Substitute, E::LeechSeedRapidSpin, E::Nightmare, E::Encore, E::Disable,
           E::Taunt, E::Torment, E::Yawn, E::Attract, E::AttractOblivious, E::AttractMentalHerb,
           E::Uproar, E::Bide, E::BideSilent, E::Stockpile, E::Charge, E::FlashFire});
    using T = hoenn::protocol::SingleTurn;
    fixed(single_turn_, ArgType::SingleTurn,
          {T::Protect, T::Endure, T::FocusPunch, T::Snatch, T::MagicCoat});
    using M = hoenn::protocol::SingleMove;
    fixed(single_move_, ArgType::SingleMove, {M::DestinyBond, M::Grudge, M::Rage});
    using C = hoenn::protocol::Cant;
    fixed(cant_, ArgType::Cant,
          {C::Sleep, C::Freeze, C::Paralysis, C::Flinch, C::Recharge, C::Attract, C::Truant,
           C::FocusPunch});
    using F = hoenn::protocol::Fail;
    fixed(fail_, ArgType::Fail,
          {F::Heal, F::Sleep, F::Poison, F::Burn, F::Freeze, F::Paralysis, F::Toxic, F::Substitute,
           F::SubstituteWeak, F::Uproar, F::UproarMsg});
    using SC = hoenn::protocol::SideCondition;
    fixed(side_, ArgType::SideStart,
          {SC::Reflect, SC::LightScreen, SC::Mist, SC::Safeguard, SC::Spikes});
    using D = hoenn::protocol::Damage;
    fixed(damage_, ArgType::Damage,
          {D::Poison, D::Burn, D::Confusion, D::Recoil, D::Spikes, D::Sandstorm, D::Hail, D::Curse,
           D::Nightmare},
          {}, 4);
    using H = hoenn::protocol::Heal;
    fixed(heal_, ArgType::Heal, {H::Silent, H::Ingrain}, {}, 4);
    using CU = hoenn::protocol::Cure;
    fixed(cure_, ArgType::CureStatus, {CU::Msg, CU::Silent, CU::NaturalCure}, {0}, 4);
  }

  // --- The amendments.

  // The amendment `line` (its tag) triggers, written before its bytes.
  void amend(const Parts& p, std::string_view next) {
    const std::string_view tag = p[1];
    // A future attack's -miss follows its -end and always has a [miss].
    // Perish Song's own misses have none (protocol::miss's `attr`).
    const bool future = future_;
    future_ = tag == "-end" && p.size() == 4 &&
              (p[3] == "move: Future Sight" || p[3] == "move: Doom Desire");
    const bool perish = !future && last_move_ == hoenn::Move::PerishSong && p.size() > 2 &&
                      p[2] == last_source_;
    if (tag == "-miss" && (future || (!perish && (miss_ || move_at_ == NONE)))) {
      // With no move line, the [miss] went nowhere (a future attack's).
      if (miss_) miss_--;
      t(ArgType::LastMiss);
    } else if (tag == "-notarget" && notarget_) {
      notarget_--;
      t(ArgType::LastNoTarget);
    } else if ((tag == "-fail" || tag == "cant") && still_) {
      still_--;
      t(ArgType::LastStill);
    } else if (tag == "-prepare" && still_ && !next.starts_with("|-anim|")) {
      still_--;
      t(ArgType::LastStill);
    } else if (tag == "-anim" && still_) {
      still_--;
      t(ArgType::LastStill);
    }
  }

  // A [still] or [notarget] move line's target: the user if the move aims
  // at it, else the foe's active Pokémon.
  hoenn::ID target_of(hoenn::ID source, hoenn::Move m) const {
    const hoenn::Player p = source.player();
    hoenn::ActivePokemon a{};
    a.types[0] = types_[uint8_t(p)][0];
    a.types[1] = types_[uint8_t(p)][1];
    if (hoenn::detail::aims_at_user(a, m)) return source;
    const hoenn::Player f = foe(p);
    return hoenn::ID::init(f, active_[uint8_t(f)]);
  }

  // --- Lines.

  void line(const Parts& p, std::string_view next) {
    need(p.size() >= 2 && p[0].empty(), "not a protocol line");
    const std::string_view tag = p[1];
    amend(p, next);
    if (tag == "move" || tag == "-anim") {
      flush();
      const bool is_move = tag == "move";
      const hoenn::ID source = ident(p[2]).id;
      const hoenn::Move m = move_named(p[3]);
      size_t i = 5;
      hoenn::protocol::MoveFrom from = hoenn::protocol::MoveFrom::None;
      hoenn::Move by = hoenn::Move::None;
      if (is_move && i < p.size() && p[i].starts_with("[from] ")) {
        const std::string_view f = after(p[i], "[from] ");
        if (f == "lockedmove") {
          from = hoenn::protocol::MoveFrom::LockedMove;
        } else {
          // "move: X" since Showdown 202b6b3; older logs print a bare "X".
          from = hoenn::protocol::MoveFrom::From;
          by = move_named(f.starts_with("move: ") ? after(f, "move: ") : f);
        }
        i++;
      }
      uint8_t still = 0, miss = 0, notarget = 0;
      for (; i < p.size(); i++) {
        if (p[i] == "[still]") still++;
        else if (p[i] == "[miss]") miss++;
        else if (p[i] == "[notarget]") notarget++;
        else need(false, "unknown move attribute");
      }
      const hoenn::ID target = p[4].empty() || p[4] == "null" ? target_of(source, m) : ident(p[4]).id;
      t(is_move ? ArgType::Move : ArgType::Anim);
      id(source);
      move(m);
      id(target);
      if (is_move) {
        b(uint8_t(from));
        if (from == hoenn::protocol::MoveFrom::From) move(by);
      }
      move_at_ = out_.size();
      last_move_ = m;
      last_source_ = p[2];
      still_ = still;
      miss_ = miss;
      notarget_ = notarget;
      return;
    }
    if (tag == "switch" || tag == "drag") {
      const hoenn::ID x = ident(p[2]).id;
      // DETAILS: species[, Llevel][, M|F][, shiny]
      const Parts d = split_details(p[3]);
      const hoenn::Species s = hoenn::Species(find(species_, d[0]));
      uint8_t level = 100;
      hoenn::Gender g = hoenn::Gender::None;
      for (size_t i = 1; i < d.size(); i++) {
        if (d[i].starts_with("L")) level = uint8_t(number(d[i].substr(1)));
        else if (d[i] == "M") g = hoenn::Gender::Male;
        else if (d[i] == "F") g = hoenn::Gender::Female;
      }
      t(tag == "switch" ? ArgType::Switch : ArgType::Drag);
      id(x);
      u16(uint16_t(s));
      b(uint8_t(g));
      b(level);
      hp(x, p[4]);
      b(uint8_t(p.size() > 5 && p[5] == "[from] Baton Pass" ? hoenn::protocol::SwitchFrom::BatonPass
                                                            : hoenn::protocol::SwitchFrom::None));
      const uint8_t side = uint8_t(x.player());
      active_[side] = x.position();
      types_[side][0] = get(s).types[0];
      types_[side][1] = get(s).types[1];
      return;
    }
    if (tag == "-damage") return damage(p);
    if (tag == "-heal") return heal(p);
    if (tag == "-sethp") {
      const hoenn::ID x = ident(p[2]).id;
      t(ArgType::SetHP);
      id(x);
      hp(x, p[3]);
      b(p.size() > 5 && p[5] == "[silent]");
      return;
    }
    if (tag == "cant") return cant(p);
    if (tag == "faint") return one(ArgType::Faint, p);
    if (tag == "turn") {
      t(ArgType::Turn);
      u16(number(p[2]));
      return;
    }
    if (tag == "win") {
      t(ArgType::Win);
      b(p[2] == names_.player[0] ? 0 : 1);
      return;
    }
    if (tag == "tie") return t(ArgType::Tie);
    if (tag == "-status") {
      const hoenn::ID x = ident(p[2]).id;
      t(ArgType::Status);
      id(x);
      b(status_[uint8_t(x.player())][x.position() - 1] = status_bits(p[3]));
      if (p.size() == 4) {
        b(uint8_t(hoenn::protocol::StatusFrom::None));
      } else if (p[4].starts_with("[from] move: ")) {
        b(uint8_t(hoenn::protocol::StatusFrom::Move));
        move(move_named(after(p[4], "[from] move: ")));
      } else {
        b(uint8_t(hoenn::protocol::StatusFrom::Ability));
        b(uint8_t(ability_named(after(p[4], "[from] ability: "))));
        id(of(p[5]));
      }
      return;
    }
    if (tag == "-curestatus") {
      const Ident x = ident(p[2]);
      t(ArgType::CureStatus);
      id(x.id);
      b(status_bits(p[3]));
      status_[uint8_t(x.id.player())][x.id.position() - 1] = 0;
      const std::string rest = join(p, 4);
      if (const auto it = cure_.find(rest); it != cure_.end()) {
        b(it->second);
        b(x.bench);
      } else {
        b(uint8_t(hoenn::protocol::Cure::Move));
        b(x.bench);
        move(move_named(after(p[4], "[from] move: ")));
      }
      return;
    }
    if (tag == "-cureteam") {
      one(ArgType::CureTeam, p);
      for (uint8_t& st : status_[uint8_t(ident(p[2]).id.player())]) st = 0;
      return;
    }
    if (tag == "-boost" || tag == "-unboost") {
      static constexpr std::string_view STATS[7] = {"atk", "def", "spe", "spa", "spd",
                                                    "accuracy", "evasion"};
      uint8_t stat = 0;
      while (stat < 7 && STATS[stat] != p[3]) stat++;
      need(stat < 7, "unknown stat");
      if (tag == "-unboost") stat |= hoenn::protocol::BOOST_DOWN;
      const bool item = p.size() > 5;
      if (item) stat |= hoenn::protocol::BOOST_ITEM;
      t(ArgType::Boost);
      id(ident(p[2]).id);
      b(stat);
      b(uint8_t(number(p[4])));
      if (item) b(item_named(after(p[5], "[from] item: ")));
      return;
    }
    if (tag == "-setboost") return one(ArgType::SetBoost, p);
    if (tag == "-copyboost") return two(ArgType::CopyBoost, p);
    if (tag == "-clearallboost") return t(ArgType::ClearAllBoost);
    if (tag == "-clearnegativeboost") return one(ArgType::ClearNegativeBoost, p);
    if (tag == "-crit") return one(ArgType::Crit, p);
    if (tag == "-supereffective") return one(ArgType::SuperEffective, p);
    if (tag == "-resisted") return one(ArgType::Resisted, p);
    if (tag == "-ohko") return t(ArgType::OHKO);
    if (tag == "-nothing") return t(ArgType::Nothing);
    if (tag == "-transform") {
      two(ArgType::Transform, p);
      const hoenn::ID x = ident(p[2]).id, target = ident(p[3]).id;
      types_[uint8_t(x.player())][0] = types_[uint8_t(target.player())][0];
      types_[uint8_t(x.player())][1] = types_[uint8_t(target.player())][1];
      return;
    }
    if (tag == "-hitcount") {
      one(ArgType::HitCount, p);
      b(uint8_t(number(p[3])));
      return;
    }
    if (tag == "-prepare") {
      one(ArgType::Prepare, p);
      move(move_named(p[3]));
      return;
    }
    if (tag == "-mustrecharge") return one(ArgType::MustRecharge, p);
    if (tag == "-miss") {
      const Ident source = ident(p[2]);
      t(ArgType::Miss);
      id(source.bench ? hoenn::protocol::benched(source.id) : source.id);
      id(ident(p[3]).id);
      return;
    }
    if (tag == "-notarget") return one(ArgType::NoTarget, p);
    if (tag == "-fail") return fail(p);
    if (tag == "-immune") return immune(p);
    if (tag == "-activate") return activate(p);
    if (tag == "-start") return start(p);
    if (tag == "-end") return end(p);
    if (tag == "-formechange") {
      one(ArgType::FormeChange, p);
      const hoenn::Type ty = p[3] == "Castform-Sunny"   ? hoenn::Type::Fire
                      : p[3] == "Castform-Rainy" ? hoenn::Type::Water
                      : p[3] == "Castform-Snowy" ? hoenn::Type::Ice
                                                 : hoenn::Type::Normal;
      b(uint8_t(ty));
      return;
    }
    if (tag == "-singleturn") {
      one(ArgType::SingleTurn, p);
      b(uint8_t(find(single_turn_, join(p, 3))));
      return;
    }
    if (tag == "-singlemove") {
      one(ArgType::SingleMove, p);
      b(uint8_t(find(single_move_, join(p, 3))));
      return;
    }
    if (tag == "-fieldactivate") {
      t(ArgType::FieldActivate);
      b(uint8_t(p[2] == "move: Perish Song" ? hoenn::protocol::FieldActivate::PerishSong
                                            : hoenn::protocol::FieldActivate::PayDay));
      return;
    }
    if (tag == "-sidestart" || tag == "-sideend") {
      t(tag == "-sidestart" ? ArgType::SideStart : ArgType::SideEnd);
      b(uint8_t(side_of(p[2])));
      if (p.size() > 4 && p[4] == "[from] move: Rapid Spin") {
        b(uint8_t(hoenn::protocol::SideCondition::SpikesRapidSpin));
        id(of(p[5]));
      } else {
        b(uint8_t(find(side_, join(p, 3))));
      }
      return;
    }
    if (tag == "-weather") {
      static constexpr std::string_view NAMES[5] = {"none", "RainDance", "SunnyDay", "Sandstorm",
                                                    "Hail"};
      uint8_t w = 0;
      while (w < 5 && NAMES[w] != p[2]) w++;
      need(w < 5, "unknown weather");
      t(ArgType::Weather);
      b(w);
      if (p.size() == 3) {
        b(uint8_t(hoenn::protocol::WeatherFrom::None));
      } else if (p[3] == "[upkeep]") {
        b(uint8_t(hoenn::protocol::WeatherFrom::Upkeep));
      } else {
        b(uint8_t(hoenn::protocol::WeatherFrom::Ability));
        b(uint8_t(ability_named(after(p[3], "[from] ability: "))));
        id(of(p[4]));
      }
      return;
    }
    if (tag == "-item") {
      one(ArgType::Item, p);
      b(item_named(p[3]));
      using F = hoenn::protocol::ItemFrom;
      const std::string_view f = p[4];
      if (f == "[from] move: Thief" || f == "[from] move: Covet") {
        b(uint8_t(f == "[from] move: Thief" ? F::Thief : F::Covet));
        id(of(p[5]));
      } else {
        b(uint8_t(f == "[from] move: Trick" ? F::Trick : F::Recycle));
      }
      return;
    }
    if (tag == "-enditem") {
      one(ArgType::EndItem, p);
      b(item_named(p[3]));
      using F = hoenn::protocol::EndItemFrom;
      if (p.size() == 4) {
        b(uint8_t(F::None));
      } else if (p[4] == "[eat]") {
        b(uint8_t(F::Eat));
      } else if (p[4] == "[from] move: Knock Off") {
        b(uint8_t(F::KnockOff));
        id(of(p[5]));
      } else if (p[5] == "[from] move: Thief") {
        b(uint8_t(F::Thief));
        id(of(p[6]));
      } else {
        b(uint8_t(F::Trick));
      }
      return;
    }
    if (tag == "-ability") {
      one(ArgType::Ability, p);
      b(uint8_t(ability_named(p[3])));
      using F = hoenn::protocol::AbilityFrom;
      if (p[4] == "boost") {
        b(uint8_t(F::Boost));
      } else if (p[4] == "[silent]") {
        b(uint8_t(F::Pressure));
      } else {
        b(uint8_t(p[5] == "[from] ability: Trace" ? F::Trace : F::RolePlay));
        b(uint8_t(ability_named(p[4])));
        id(of(p[6]));
      }
      return;
    }
    need(false, "unknown line");
  }

  // "Species, L50, M, shiny" -> its comma-separated parts.
  static Parts split_details(std::string_view s) {
    Parts d;
    size_t start = 0;
    while (true) {
      const size_t c = s.find(", ", start);
      d.push_back(s.substr(start, c == std::string_view::npos ? c : c - start));
      if (c == std::string_view::npos) return d;
      start = c + 2;
    }
  }

  void one(ArgType a, const Parts& p) {
    t(a);
    id(ident(p[2]).id);
  }
  void two(ArgType a, const Parts& p) {
    one(a, p);
    id(ident(p[3]).id);
  }

  void damage(const Parts& p) {
    const hoenn::ID x = ident(p[2]).id;
    t(ArgType::Damage);
    id(x);
    // The engine faints a Pokémon before writing the damage that KOs it
    // (passive_damage, which clears the status) for the residuals, the
    // abilities and a Ghost's Curse on itself; not for a hit, recoil,
    // confusion or Spikes.
    const std::string_view from = p.size() > 4 ? p[4] : std::string_view();
    const bool cleared = from == "[from] psn" || from == "[from] brn" ||
                         from == "[from] Leech Seed" || from == "[from] Sandstorm" ||
                         from == "[from] Hail" || from == "[from] Curse" ||
                         from == "[from] Nightmare" || from.starts_with("[from] move: ") ||
                         from.starts_with("[from] ability: ") || (from.empty() && x == curser_);
    curser_ = hoenn::protocol::NO_ID;
    hp(x, p[3], cleared);
    using D = hoenn::protocol::Damage;
    if (p.size() == 4) return b(uint8_t(D::None));
    const std::string rest = join(p, 4);
    if (const auto it = damage_.find(rest); it != damage_.end()) return b(it->second);
    if (p[4] == "[from] Leech Seed") {
      b(uint8_t(D::LeechSeed));
      id(of(p[5]));
    } else if (p[4].starts_with("[from] move: ")) {
      b(uint8_t(D::Bound));
      move(move_named(after(p[4], "[from] move: ")));
    } else {
      b(uint8_t(D::Ability));
      b(uint8_t(ability_named(after(p[4], "[from] ability: "))));
      id(of(p[5]));
    }
  }

  void heal(const Parts& p) {
    const hoenn::ID x = ident(p[2]).id;
    t(ArgType::Heal);
    id(x);
    hp(x, p[3]);
    using H = hoenn::protocol::Heal;
    if (p.size() == 4) return b(uint8_t(H::None));
    const std::string rest = join(p, 4);
    if (const auto it = heal_.find(rest); it != heal_.end()) return b(it->second);
    const hoenn::ID of_id = p.size() > 5 && p[5].starts_with("[of] ") ? of(p[5]) : hoenn::protocol::NO_ID;
    if (p[4] == "[from] drain") {
      b(uint8_t(H::Drain));
      id(of_id);
    } else if (p[4].starts_with("[from] item: ")) {
      b(uint8_t(H::Item));
      b(item_named(after(p[4], "[from] item: ")));
      id(of_id);
    } else if (p[4].starts_with("[from] ability: ")) {
      b(uint8_t(H::Ability));
      b(uint8_t(ability_named(after(p[4], "[from] ability: "))));
      id(of_id);
    } else {
      need(p[4] == "[from] move: Wish", "unknown heal");
      b(uint8_t(H::Wish));
      const std::string_view nick = after(p[5], "[wisher] ");
      uint8_t pos = 0;
      while (pos < 6 && names_.nickname[uint8_t(x.player())][pos] != nick) pos++;
      need(pos < 6, "unknown wisher");
      b(uint8_t(pos + 1));
    }
  }

  void cant(const Parts& p) {
    const hoenn::ID x = ident(p[2]).id;
    t(ArgType::Cant);
    id(x);
    using C = hoenn::protocol::Cant;
    const std::string rest = join(p, 3);
    if (const auto it = cant_.find(rest); it != cant_.end()) return b(it->second);
    const std::string_view r = p[3];
    if (r == "nopp") {
      const auto named = moves_.find(p[4]);
      if (named != moves_.end()) {
        b(uint8_t(C::PP));
        u16(named->second);
      } else {
        b(uint8_t(C::SleepTalkPP));
        u16(find(move_ids_, p[4]));
      }
      return;
    }
    const C c = r == "move: Taunt"     ? C::Taunt
                : r == "Disable"       ? C::Disable
                : r == "move: Imprison" ? C::Imprison
                                       : C::Damp;
    need(c != C::Damp || r == "ability: Damp", "unknown cant");
    b(uint8_t(c));
    move(move_named(p[4]));
    if (c == C::Damp) id(of(p[5]));
  }

  void fail(const Parts& p) {
    const hoenn::ID x = ident(p[2]).id;
    t(ArgType::Fail);
    id(x);
    using F = hoenn::protocol::Fail;
    if (p.size() == 3) return b(uint8_t(F::None));
    const std::string rest = join(p, 3);
    if (const auto it = fail_.find(rest); it != fail_.end()) return b(it->second);
    size_t i = 3;
    if (p[i] == "unboost") {
      b(uint8_t(F::Unboost));
      i++;
      if (p[i] == "atk" || p[i] == "accuracy") i++;
    } else {
      b(uint8_t(F::Ability));
    }
    b(uint8_t(ability_named(after(p[i], "[from] ability: "))));
  }

  void immune(const Parts& p) {
    one(ArgType::Immune, p);
    using I = hoenn::protocol::Immune;
    if (p.size() == 3) return b(uint8_t(I::None));
    if (p[3] == "[ohko]") return b(uint8_t(I::OHKO));
    if (p[3] == "confusion") {
      b(uint8_t(I::Confusion));
      b(uint8_t(ability_named(after(p[4], "[from] ability: "))));
      return;
    }
    b(uint8_t(I::Ability));
    b(uint8_t(ability_named(after(p[3], "[from] ability: "))));
  }

  void activate(const Parts& p) {
    // Showdown's gen 3 Beat Up announces each party member's hit,
    // `|-activate|SOURCE|move: Beat Up|[of] NAME` with the member's bare
    // name (data/mods/gen3/moves.ts); hoenn's log has no such line (hoenn's
    // master-replay report leaves it out), so it's dropped here: no token,
    // as in training. (Read as an ident, its [of] failed the whole battle's
    // parse: pkmn.ai's arena test, 2026-11-27.)
    if (p.size() > 3 && p[3] == "move: Beat Up") return;
    one(ArgType::Activate, p);
    using A = hoenn::protocol::Activate;
    const std::string rest = join(p, 3);
    if (const auto it = activate_.find(rest); it != activate_.end()) return b(it->second);
    const std::string_view e = p[3];
    if (e.starts_with("ability: ")) {
      b(uint8_t(A::Ability));
      b(uint8_t(ability_named(after(e, "ability: "))));
      return;
    }
    if (e == "item: Leppa Berry") {
      b(uint8_t(A::Leppa));
      move(move_named(p[4]));
      return;
    }
    if (e == "Skill Swap") {
      b(uint8_t(A::SkillSwap));
      id(of(p[6]));
      return;
    }
    const std::string_view m = after(e, "move: ");
    if (m == "Mimic" || m == "Grudge") {
      b(uint8_t(m == "Mimic" ? A::Mimic : A::Grudge));
      move(move_named(p[4]));
      return;
    }
    if (m == "Magnitude") {
      b(uint8_t(A::Magnitude));
      b(uint8_t(number(p[4])));
      return;
    }
    if (m == "Spite") {
      b(uint8_t(A::Spite));
      u16(find(move_ids_, p[4]));
      b(uint8_t(number(p[5])));
      return;
    }
    const A a = m == "Attract"       ? A::Attract
                : m == "Lock-On"     ? A::LockOn
                : m == "Mind Reader" ? A::MindReader
                : m == "Snatch"      ? A::Snatch
                : m == "Trick"       ? A::Trick
                                     : A::Bound;
    b(uint8_t(a));
    if (a == A::Bound) move(move_named(m));
    id(of(p[4]));
  }

  void start(const Parts& p) {
    const hoenn::ID x = ident(p[2]).id;
    one(ArgType::Start, p);
    using S = hoenn::protocol::Start;
    const std::string rest = join(p, 3);
    if (const auto it = start_.find(rest); it != start_.end()) return b(it->second);
    const std::string_view e = p[3];
    if (e == "Curse" || e == "move: Yawn") {
      b(uint8_t(e == "Curse" ? S::Curse : S::Yawn));
      id(of(p[4]));
      if (e == "Curse") curser_ = of(p[4]);
    } else if (e == "Attract") {
      b(uint8_t(S::AttractCuteCharm));
      id(of(p[5]));
    } else if (e == "Disable") {
      b(uint8_t(S::Disable));
      move(move_named(p[4]));
    } else if (e == "typechange") {
      const bool color = p.size() > 5;
      const hoenn::Type ty = hoenn::Type(find(types_by_name_, p[4]));
      b(uint8_t(color ? S::ColorChange : S::TypeChange));
      b(uint8_t(ty));
      types_[uint8_t(x.player())][0] = types_[uint8_t(x.player())][1] = ty;
    } else if (e.starts_with("stockpile")) {
      b(uint8_t(S::Stockpile));
      b(uint8_t(number(after(e, "stockpile"))));
    } else {
      b(uint8_t(S::Perish));
      b(uint8_t(number(after(e, "perish"))));
    }
  }

  void end(const Parts& p) {
    one(ArgType::End, p);
    using E = hoenn::protocol::End;
    const std::string rest = join(p, 3);
    if (const auto it = end_.find(rest); it != end_.end()) return b(it->second);
    // Its [of] is the Pokémon itself, so the fixed form only matches one.
    if (p[3] == "Leech Seed") return b(uint8_t(E::LeechSeedRapidSpin));
    if (p.size() > 4 && p[4] == "[partiallytrapped]") {
      b(uint8_t(p.size() > 5 ? E::BoundSilent : E::Bound));
      move(move_named(p[3]));
      return;
    }
    b(uint8_t(E::FutureMove));
    move(move_named(after(p[3], "move: ")));
  }
};

} // namespace birch

// Checks the text parser (src/text_parser.hpp) by round trip: each update's
// binary log -> format.hpp's text -> TextParser -> the same bytes exactly.
// Three streams per update: the omniscient log (its |split| triplets read by
// the exact line), and each player's view (hoenn's view.hpp, formatted as
// Stream::View: Showdown's stream for that player, with the other side's
// nicknames numbered as the view numbers them). The views are what the
// ladder's text gives.
//
// Random self-play on truly random teams (src/random_team.hpp), random
// choices. Nicknames are the species' names, made distinct within a side
// (repeats get " 2", " 3", ...), since the text names Pokémon by nickname.
// A mismatch is counted by the first differing message's kind and printed
// with its update's text and both messages' bytes.
//
// Two losses are the text's, not the parser's, and are ignored: the sleep
// counter and Rest flag ("slp" parses as Status::slp(1)), and a typed Hidden
// Power's move ID ("Hidden Power" parses as Move::HiddenPower). See
// CLAUDE.md, "The status byte".
//
//   g++ -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tests/cpp/check_text_parser.cpp
//   ./a.out [games [seed]]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "data/display.hpp"
#include "format.hpp"
#include "helpers.hpp"
#include "log.hpp"
#include "mechanics.hpp"
#include "options.hpp"
#include "random_team.hpp"
#include "text_parser.hpp"
#include "view.hpp"

using hoenn::protocol::ArgType;

namespace {

using Logged = hoenn::Options<hoenn::protocol::FixedLog, hoenn::NullChance, hoenn::NullCalc>;

struct Counts {
  std::map<std::string, uint64_t> failures;
  uint64_t updates = 0, games = 0, bytes = 0;
  int printed = 0;
};

// The bytes of the message at `m`, its ArgType byte included.
size_t size(const uint8_t* m) {
  const ArgType type = ArgType(m[0]);
  return type == ArgType::None ? 1 : 1 + hoenn::protocol::message_size(type, m + 1);
}

uint16_t u16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}

// Whether byte `k` of the message at `m` is a status byte, at the offsets
// view.hpp's View::apply rewrites.
bool status_at(const uint8_t* m, size_t k) {
  switch (ArgType(m[0])) {
  case ArgType::Damage:
  case ArgType::Heal:
  case ArgType::SetHP: return k == 2 + 4;
  case ArgType::Switch:
  case ArgType::Drag: return k == 6 + 4;
  case ArgType::Status:
  case ArgType::CureStatus: return k == 2;
  default: return false;
  }
}

std::string hex(const uint8_t* m, size_t n) {
  std::string s;
  char b[4];
  for (size_t i = 0; i < n; i++) {
    std::snprintf(b, sizeof b, "%02x ", m[i]);
    s += b;
  }
  return s;
}

// A message's kind: its formatted tag, or the amendment's name.
std::string kind(const uint8_t* m, const hoenn::format::Names& names) {
  switch (ArgType(m[0])) {
  case ArgType::None: return "end";
  case ArgType::LastStill: return "[still]";
  case ArgType::LastMiss: return "[miss]";
  case ArgType::LastNoTarget: return "[notarget]";
  default: break;
  }
  std::vector<uint8_t> one(m, m + size(m));
  one.push_back(uint8_t(ArgType::None));
  const std::vector<std::string> out = hoenn::format::Formatter(names).format(one);
  if (out.empty()) return "type " + std::to_string(m[0]);
  const std::string& s = out.size() == 3 ? out[1] : out[0];
  return s.substr(0, s.find('|', 1));
}

// Whether `a` (the truth) and `b` (parsed), one message each of `n` bytes,
// differ only by the text's losses.
bool explained(const uint8_t* a, const uint8_t* b, size_t n) {
  for (size_t k = 0; k < n; k++) {
    if (a[k] == b[k]) continue;
    if (hoenn::Status{a[k]}.asleep() && b[k] == hoenn::Status::slp(1).bits && status_at(a, k)) continue;
    bool hp = false;
    for (const size_t at : {k, k - 1}) {
      if (k == 0 && at == k - 1) continue;
      if (at + 2 > n) continue;
      const uint16_t x = u16(a + at), y = u16(b + at);
      hp |= x >= uint16_t(hoenn::Move::HiddenPowerFighting) && x <= uint16_t(hoenn::Move::HiddenPowerDark) &&
            y == uint16_t(hoenn::Move::HiddenPower);
    }
    if (!hp) return false;
  }
  return true;
}

// The first message where `a` (the truth) and `b` (parsed) differ beyond the
// text's losses, as the two messages' offsets; {SIZE_MAX, SIZE_MAX} if none.
std::pair<size_t, size_t> first_difference(std::span<const uint8_t> a,
                                           std::span<const uint8_t> b) {
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    const size_t n = size(a.data() + i);
    const size_t m = size(b.data() + j);
    if (n != m || a[i] != b[j]) return {i, j};
    if (std::memcmp(a.data() + i, b.data() + j, n) != 0 &&
        !explained(a.data() + i, b.data() + j, n)) {
      return {i, j};
    }
    if (ArgType(a[i]) == ArgType::None) return {SIZE_MAX, SIZE_MAX};
    i += n;
    j += m;
  }
  return i == a.size() && j == b.size() ? std::pair{SIZE_MAX, SIZE_MAX} : std::pair{i, j};
}

// One stream's round trip: `bytes` -> `formatter`'s text -> `parser`, which
// must give `bytes` back. Failures are counted under `stream`.
void round_trip(const char* stream, std::span<const uint8_t> bytes, hoenn::format::Formatter& formatter,
                const hoenn::format::Names& names, birch::TextParser& parser, uint64_t game,
                uint16_t turn, Counts& n) {
  const std::vector<std::string> lines = formatter.format(bytes);
  const std::vector<uint8_t> parsed = parser.parse(lines);
  const auto [i, j] = first_difference(bytes, parsed);
  n.updates++;
  n.bytes += bytes.size();
  if (i == SIZE_MAX) return;
  const std::string what = std::string(stream) + " " +
                           (i < bytes.size() ? kind(bytes.data() + i, names)
                                             : "extra " + kind(parsed.data() + j, names));
  n.failures[what]++;
  static const char* only = getenv("ONLY");
  if ((!only || what.find(only) != std::string::npos) && n.printed < 12 &&
      n.failures[what] <= 2) {
    n.printed++;
    const auto msg = [](std::span<const uint8_t> s, size_t at) {
      return at < s.size() ? hex(s.data() + at, size(s.data() + at)) : std::string("(end)");
    };
    std::printf("FAIL %s (game %llu, turn %u)\n  truth  %s\n  parsed %s\n", what.c_str(),
                (unsigned long long)game, turn, msg(bytes, i).c_str(), msg(parsed, j).c_str());
    for (const std::string& l : lines) std::printf("  %s\n", l.c_str());
  }
}

// `viewed` is `names` as `view` numbers the other side, as hoenn's
// check_view: its nth Pokémon to appear is n, and one not yet seen has no name.
void view_names(const hoenn::format::Names& names, const hoenn::protocol::View& view, hoenn::format::Names& viewed) {
  viewed = names;
  const size_t other = size_t(foe(view.player));
  for (size_t i = 0; i < 6; i++) viewed.nickname[other][i].clear();
  for (size_t i = 0; i < 6; i++) {
    const uint8_t k = view.numbers[i];
    if (k == 0) continue;
    viewed.nickname[other][k - 1] = names.nickname[other][i];
    viewed.shiny[other][k - 1] = names.shiny[other][i];
  }
}

void play(const hoenn::Team& t1, const hoenn::Team& t2, uint64_t seed, uint64_t game, std::mt19937_64& rng,
          Counts& n) {
  hoenn::Battle battle = *hoenn::helpers::init_battle(seed, t1, t2);
  std::vector<uint8_t> buffer(hoenn::protocol::MAX_LOG_SIZE), copy;
  hoenn::protocol::Writer writer{buffer.data(), buffer.size(), 0};
  Logged o{hoenn::protocol::fixed_log(writer), {}, {}};
  hoenn::format::Names names;
  const hoenn::Team* teams[2] = {&t1, &t2};
  for (size_t s = 0; s < 2; s++) {
    std::map<std::string, int> seen;
    for (size_t i = 0; i < teams[s]->size(); i++) {
      std::string nick(hoenn::display::SPECIES_NAMES[uint16_t((*teams[s])[i].species)]);
      const int k = ++seen[nick];
      if (k > 1) nick += " " + std::to_string(k);
      names.nickname[s][i] = nick;
    }
  }
  hoenn::format::Formatter omniscient(names);
  birch::TextParser parser(names);
  // Each player's stream: the view, its names (updated in place, as the
  // parser and formatter hold them by reference), its formatter and parser.
  hoenn::protocol::View views[2] = {{hoenn::Player::P1}, {hoenn::Player::P2}};
  hoenn::format::Names viewed[2] = {names, names};
  hoenn::format::Formatter formatters[2] = {hoenn::format::Formatter(viewed[0], false, hoenn::format::Stream::View),
                                     hoenn::format::Formatter(viewed[1], false, hoenn::format::Stream::View)};
  birch::TextParser parsers[2] = {birch::TextParser(viewed[0]), birch::TextParser(viewed[1])};

  hoenn::Choice c1 = hoenn::Choice::pass(), c2 = hoenn::Choice::pass();
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> o1{}, o2{};
  while (true) {
    writer.reset();
    const uint16_t turn = battle.turn;
    const hoenn::Result result = update(battle, c1, c2, o);
    const std::span<const uint8_t> bytes(buffer.data(), writer.pos);
    round_trip("omniscient", bytes, omniscient, names, parser, game, turn, n);
    for (size_t p = 0; p < 2; p++) {
      copy.assign(bytes.begin(), bytes.end());
      copy.resize(views[p].apply(copy));
      view_names(names, views[p], viewed[p]);
      round_trip(p == 0 ? "p1" : "p2", copy, formatters[p], viewed[p], parsers[p], game, turn, n);
    }
    if (result.over()) break;
    const uint8_t n1 = hoenn::choices(battle, hoenn::Player::P1, result.p1(), o1);
    const uint8_t n2 = choices(battle, hoenn::Player::P2, result.p2(), o2);
    c1 = o1[std::uniform_int_distribution<uint8_t>(0, n1 - 1)(rng)];
    c2 = o2[std::uniform_int_distribution<uint8_t>(0, n2 - 1)(rng)];
  }
  n.games++;
}

} // namespace

int main(int argc, char** argv) {
  const uint64_t games = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1000;
  const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;

  std::mt19937_64 rng(seed);
  Counts n;
  for (uint64_t g = 0; g < games; g++) {
    const hoenn::Team t1 = hoenn::random_team(rng);
    const hoenn::Team t2 = hoenn::random_team(rng);
    play(t1, t2, rng(), g, rng, n);
  }
  std::printf("%llu games, %llu updates (three streams each), %llu bytes\n", (unsigned long long)n.games,
              (unsigned long long)n.updates, (unsigned long long)n.bytes);
  uint64_t total = 0;
  for (const auto& [what, count] : n.failures) {
    std::printf("  %-28s %llu\n", what.c_str(), (unsigned long long)count);
    total += count;
  }
  std::printf("%llu updates differ\n", (unsigned long long)total);
  return total != 0;
}

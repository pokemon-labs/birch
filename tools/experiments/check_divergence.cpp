// The divergence test (CLAUDE.md, "Testing"): the completeness half of
// soundness. Worlds A and B differ in one field of one of the foe's (P2's)
// sets: its item, its ability, or one move. A plays a rollout from a seed
// with random choices. B follows it as hoenn's realizability test does
// (check_showdown): per update, the same choices, `update` rerun from fresh
// seeds after randomize_hidden until P1's view of B's log equals P1's view of
// A's, up to --tries. The first update no try matches is a divergence, and
// the field's domain on A's log must rule B out there.
//
// What P1 observes per update: its view of the log (hoenn's view.hpp, HP as
// percentages), the Result (who chooses next, or the end), and P1's own legal
// choices after it (the request). The foe's choices aren't observed, so when
// A's choice for P2 isn't legal in B (B lacks the move A chose), each try
// picks one of B's legal choices at random.
//
// Each update's first try is A's own branch: A's RNG state, and A's chance
// branches forced through Calc. A match there keeps B's hidden state (the
// foe's exact HP behind a percentage, the counters) as close to A's as the
// field allows; a random first match can leave a different exact HP behind
// the same percent and fail later on a branch B could have taken.
//
// The model on A's log is the field's observation as its constructor builds
// it (species, OU, Assumptions::None): no tracker exists yet, so every
// divergence fails, and the failures, counted by field and by the first view
// line that differs, list the observations the tracker must handle.
// Stat-caused divergences (Choice Band's damage) fail until the stat model
// is wired in (CLAUDE.md: stat tracking comes last).
//
//   g++ -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tools/experiments/check_divergence.cpp
//   ./a.out [games [seed [tries [teams dir]]]] [--verbose]

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "chance.hpp"
#include "data/display.hpp"
#include "format.hpp"
#include "helpers.hpp"
#include "log.hpp"
#include "mechanics.hpp"
#include "options.hpp"
#include "showdown.hpp"
#include "view.hpp"
#include "model/ability_obs.hpp"
#include "model/item_obs.hpp"
#include "model/move_obs.hpp"

namespace {

using Team = std::vector<hoenn::helpers::Pokemon>;
using Bytes = std::vector<uint8_t>;
using Tried = hoenn::Options<hoenn::protocol::FixedLog, hoenn::Chance<>, hoenn::Calc>;
using Recorded = hoenn::Options<hoenn::protocol::FixedLog, hoenn::Chance<>, hoenn::NullCalc>;

enum class Field : uint8_t { Item, Ability, Move, FIELDS };
constexpr const char* FIELD_NAMES[] = {"item", "ability", "move"};

const char* species_name(hoenn::Species s) { return hoenn::display::SPECIES_NAMES[size_t(s)].data(); }

// One field of one set, A's value and B's.
struct Swap {
  Field field;
  uint8_t member; // party index in P2's team
  uint8_t slot;   // the move slot, for Field::Move
  uint16_t a, b;

  std::string value(uint16_t v) const {
    switch (field) {
    case Field::Item: return std::string(hoenn::display::ITEM_NAMES[v]);
    case Field::Ability: return std::string(hoenn::display::ABILITY_NAMES[v]);
    default: return std::string(hoenn::display::MOVE_NAMES[v]);
    }
  }
  void apply(hoenn::helpers::Pokemon& p, uint16_t v) const {
    switch (field) {
    case Field::Item: p.item = hoenn::Item(v); break;
    case Field::Ability: p.ability = hoenn::Ability(v); break;
    default: p.moves[slot] = hoenn::Move(v); break;
    }
  }
  // Whether the field's observation still allows B. The constructor's
  // domain for now; the tracker's on A's log once it exists.
  bool model_allows_b(hoenn::Species species) const {
    switch (field) {
    case Field::Item: return birch::ItemObs(species, birch::Format::OU, birch::Assumptions::None)[hoenn::Item(b)];
    case Field::Ability:
      return birch::AbilityObs(species, birch::Format::OU, birch::Assumptions::None)[hoenn::Ability(b)];
    default:
      return birch::MoveObs(species, birch::Format::OU, birch::Assumptions::None)[hoenn::Move(b)] !=
             birch::Knows::CantHave;
    }
  }
};

// A swap on P2's team, B drawn uniformly from what the field's observation
// allows that differs from A's and that hoenn builds; A and B are the real set and the swapped
// one, in either order. None if the drawn field has no other value.
std::optional<Swap> draw_swap(const Team& t2, std::mt19937_64& rng) {
  Swap s{};
  s.field = Field(rng() % size_t(Field::FIELDS));
  s.member = uint8_t(rng() % t2.size());
  const hoenn::helpers::Pokemon& p = t2[s.member];
  std::vector<uint16_t> others;
  switch (s.field) {
  case Field::Item: {
    s.a = uint16_t(p.item);
    const birch::ItemObs obs(p.species, birch::Format::OU, birch::Assumptions::None);
    for (size_t i = 0; i < hoenn::ITEMS; ++i)
      if (obs[hoenn::Item(i)] && i != s.a) others.push_back(uint16_t(i));
    break;
  }
  case Field::Ability: {
    s.a = uint16_t(p.ability);
    const birch::AbilityObs obs(p.species, birch::Format::OU, birch::Assumptions::None);
    for (size_t i = 0; i < hoenn::ABILITIES; ++i)
      if (obs[hoenn::Ability(i)] && i != s.a) others.push_back(uint16_t(i));
    break;
  }
  default: {
    uint8_t n = 0;
    while (n < 4 && p.moves[n] != hoenn::Move::None) n++;
    if (n == 0) return std::nullopt;
    s.slot = uint8_t(rng() % n);
    s.a = uint16_t(p.moves[s.slot]);
    const birch::MoveObs obs(p.species, birch::Format::OU, birch::Assumptions::None);
    for (size_t m = 1; m < hoenn::MOVES; ++m) {
      if (obs[hoenn::Move(m)] == birch::Knows::CantHave) continue;
      if (std::find(p.moves, p.moves + n, hoenn::Move(m)) != p.moves + n) continue;
      others.push_back(uint16_t(m));
    }
  }
  }
  // Values hoenn won't build (a typed Hidden Power) aren't swaps.
  std::erase_if(others, [&](uint16_t v) {
    hoenn::helpers::Pokemon q = p;
    s.apply(q, v);
    return hoenn::helpers::check_pokemon(q) != nullptr;
  });
  if (others.empty()) return std::nullopt;
  s.b = others[rng() % others.size()];
  if (rng() & 1) std::swap(s.a, s.b);
  return s;
}

// The names as P1's view numbers P2's side (check_view's viewed_names).
hoenn::format::Names viewed_names(const hoenn::format::Names& names, const hoenn::protocol::View& view) {
  hoenn::format::Names out = names;
  for (size_t i = 0; i < 6; i++) out.nickname[1][i] = "<unseen>";
  for (size_t i = 0; i < 6; i++)
    if (view.numbers[i] != 0) out.nickname[1][view.numbers[i] - 1] = names.nickname[1][i];
  return out;
}

std::vector<std::string> view_lines(const hoenn::format::Names& names, const hoenn::protocol::View& after, const Bytes& v) {
  hoenn::format::Formatter f(viewed_names(names, after), false, hoenn::format::Stream::View);
  return f.format(std::span<const uint8_t>(v.data(), v.size()));
}

// What P1 observes of one update.
struct Seen {
  Bytes view;
  hoenn::protocol::View viewer; // after this update
  hoenn::Result result;
  std::vector<hoenn::Choice> choices; // P1's, after it; empty once over

  bool operator==(const Seen& o) const {
    return view == o.view && result == o.result && choices == o.choices;
  }
};

std::vector<hoenn::Choice> p1_choices(const hoenn::Battle& b, hoenn::Result r) {
  if (r.over()) return {};
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> c{};
  const uint8_t n = hoenn::choices(b, hoenn::Player::P1, r.p1(), c);
  return {c.begin(), c.begin() + n};
}

// `bytes` (one update's log) through `viewer`, which advances.
Bytes view_of(hoenn::protocol::View& viewer, const uint8_t* bytes, size_t n) {
  Bytes v(bytes, bytes + n);
  v.resize(viewer.apply(v));
  return v;
}

struct Step {
  hoenn::Choice x, y;
  hoenn::RNG rng;         // A's, before the update
  hoenn::Actions actions; // A's chance branches
  Seen seen;
};

// A's rollout: random choices from `seed` until the end or `cap` updates.
std::vector<Step> rollout(hoenn::Battle battle, std::mt19937_64& rng, size_t cap) {
  std::vector<Step> steps;
  Bytes buffer(hoenn::protocol::MAX_LOG_SIZE);
  hoenn::protocol::View viewer{hoenn::Player::P1};
  hoenn::Result r = hoenn::Result::start();
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> c1{}, c2{};
  for (size_t k = 0; k < cap && !r.over(); ++k) {
    hoenn::Choice x = hoenn::Choice::pass(), y = hoenn::Choice::pass();
    if (k > 0) {
      const uint8_t n1 = choices(battle, hoenn::Player::P1, r.p1(), c1);
      const uint8_t n2 = choices(battle, hoenn::Player::P2, r.p2(), c2);
      x = c1[rng() % n1];
      y = c2[rng() % n2];
    }
    hoenn::protocol::Writer writer{buffer.data(), buffer.size(), 0};
    Recorded o{hoenn::protocol::fixed_log(writer), {}, {}};
    const hoenn::RNG before = battle.rng;
    r = update(battle, x, y, o);
    Step s{x, y, before, o.chance.actions, {}};
    s.seen.view = view_of(viewer, buffer.data(), writer.pos);
    s.seen.viewer = viewer;
    s.seen.result = r;
    s.seen.choices = p1_choices(battle, r);
    steps.push_back(std::move(s));
  }
  return steps;
}

struct Divergence {
  size_t update;
  uint16_t turn;
  std::string a_line, b_line; // the first differing observation
  std::string key;            // both lines' message types and [from], for the tally
};

// A view line as its message type and [from], if any.
std::string key_of(const std::string& line) {
  if (line.empty()) return "(none)";
  if (line[0] != '|') return line;
  const size_t e = line.find('|', 1);
  std::string k = line.substr(0, e == std::string::npos ? line.size() : e);
  const size_t f = line.find("[from] ");
  if (f != std::string::npos) {
    const size_t g = line.find('|', f);
    k += " " + line.substr(f, g == std::string::npos ? std::string::npos : g - f);
  }
  return k;
}

// Follows A's steps in B; the first update no try matches, if any.
std::optional<Divergence> follow(hoenn::Battle battle, const std::vector<Step>& steps, const hoenn::format::Names& names,
                                 uint64_t tries, std::mt19937_64& rng) {
  Bytes buffer(hoenn::protocol::MAX_LOG_SIZE);
  hoenn::protocol::View viewer{hoenn::Player::P1};
  hoenn::Durations durations{};
  hoenn::Result r = hoenn::Result::start();
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> c2{};
  for (size_t k = 0; k < steps.size(); ++k) {
    const Step& step = steps[k];
    uint8_t n2 = 0;
    bool y_legal = true;
    if (k > 0) {
      n2 = choices(battle, hoenn::Player::P2, r.p2(), c2);
      y_legal = std::find(c2.begin(), c2.begin() + n2, step.y) != c2.begin() + n2;
    }
    // The try whose view shares the longest prefix with A's, for the report.
    std::vector<std::string> best;
    size_t best_prefix = 0;
    bool matched = false;
    const std::vector<std::string> want = view_lines(names, step.seen.viewer, step.seen.view);
    for (uint64_t t = 0; t < tries && !matched; ++t) {
      hoenn::Battle copy = battle;
      hoenn::protocol::Writer writer{buffer.data(), buffer.size(), 0};
      Tried o{hoenn::protocol::fixed_log(writer), {}, {}};
      o.chance.durations = durations;
      if (t == 0) {
        copy.rng = step.rng;
        o.calc.overrides = step.actions;
      } else {
        copy.rng.seed = rng();
        hoenn::randomize_hidden(copy, durations);
      }
      const hoenn::Choice y = y_legal ? step.y : c2[rng() % n2];
      Seen seen;
      seen.result = update(copy, step.x, y, o);
      hoenn::protocol::View v = viewer;
      seen.view = view_of(v, buffer.data(), writer.pos);
      seen.viewer = v;
      seen.choices = p1_choices(copy, seen.result);
      if (seen == step.seen) {
        matched = true;
        battle = copy;
        viewer = v;
        durations = o.chance.durations;
        r = seen.result;
        break;
      }
      std::vector<std::string> got = view_lines(names, v, seen.view);
      if (seen.view == step.seen.view) {
        got.push_back(seen.result != step.seen.result ? "(the Result differs)" : "(P1's choices differ)");
      }
      size_t i = 0;
      while (i < got.size() && i < want.size() && got[i] == want[i]) i++;
      if (t == 0 || i > best_prefix) {
        best_prefix = i;
        best = std::move(got);
      }
    }
    if (matched) continue;
    Divergence d{k, battle.turn, {}, {}, {}};
    d.a_line = best_prefix < want.size() ? want[best_prefix] : "(none)";
    d.b_line = best_prefix < best.size() ? best[best_prefix] : "(none)";
    d.key = key_of(d.a_line) + "  /  " + key_of(d.b_line);
    return d;
  }
  return std::nullopt;
}

} // namespace

int main(int argc, char** argv) {
  bool verbose = false;
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--verbose") == 0) verbose = true;
    else args.push_back(argv[i]);
  }
  const uint64_t games = args.size() > 0 ? std::strtoull(args[0].c_str(), nullptr, 10) : 100;
  const uint64_t seed = args.size() > 1 ? std::strtoull(args[1].c_str(), nullptr, 10) : 1;
  const uint64_t tries = args.size() > 2 ? std::strtoull(args[2].c_str(), nullptr, 10) : 1000;
  const std::string dir = args.size() > 3 ? args[3] : std::string(getenv("HOME")) + "/hoenn/teams/ou";

  std::vector<std::string> files;
  for (const auto& e : std::filesystem::directory_iterator(dir))
    if (e.path().extension() == ".txt") files.push_back(e.path().string());
  std::sort(files.begin(), files.end());
  std::vector<Team> teams;
  for (const std::string& file : files) {
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    hoenn::RNG parse_rng{0};
    for (const auto& t : hoenn::showdown::parse_teams(ss.str(), parse_rng))
      if (t.value) teams.push_back(t.value->pokemon);
  }
  if (teams.empty()) {
    std::fprintf(stderr, "no teams in %s\n", dir.c_str());
    return 2;
  }

  std::mt19937_64 rng(seed);
  uint64_t played = 0, unbuilt = 0, diverged = 0, failures = 0;
  uint64_t per_field[3][2] = {}; // [field][diverged]
  std::map<std::string, uint64_t> by_key;
  std::map<std::string, std::string> example;
  for (uint64_t g = 0; g < games; ++g) {
    const Team& t1 = teams[rng() % teams.size()];
    Team t2 = teams[rng() % teams.size()];
    const std::optional<Swap> s = draw_swap(t2, rng);
    if (!s) {
      g--;
      continue;
    }
    Team a = t2, b = t2;
    s->apply(a[s->member], s->a);
    s->apply(b[s->member], s->b);
    const uint64_t battle_seed = rng() >> 1;
    const std::optional<hoenn::Battle> wa = hoenn::helpers::init_battle(battle_seed, t1, a);
    const std::optional<hoenn::Battle> wb = hoenn::helpers::init_battle(battle_seed, t1, b);
    if (!wa || !wb) {
      unbuilt++;
      continue;
    }
    hoenn::format::Names names;
    for (size_t i = 0; i < t1.size(); ++i) names.nickname[0][i] = species_name(t1[i].species);
    for (size_t i = 0; i < t2.size(); ++i) names.nickname[1][i] = species_name(t2[i].species);

    played++;
    const std::vector<Step> steps = rollout(*wa, rng, 1000);
    const std::optional<Divergence> d = follow(*wb, steps, names, tries, rng);
    const hoenn::Species species = t2[s->member].species;
    per_field[size_t(s->field)][d.has_value()]++;
    if (!d) {
      if (verbose)
        std::printf("game %llu: %s %s %s -> %s: no divergence in %zu updates\n", (unsigned long long)g,
                    species_name(species), FIELD_NAMES[size_t(s->field)], s->value(s->a).c_str(),
                    s->value(s->b).c_str(), steps.size());
      continue;
    }
    diverged++;
    const bool fail = s->model_allows_b(species);
    failures += fail;
    const std::string key = std::string(FIELD_NAMES[size_t(s->field)]) + "  " + d->key;
    by_key[key]++;
    if (!example.count(key))
      example[key] = s->value(s->a) + " vs " + s->value(s->b) + " on " + species_name(species) + ": " + d->a_line;
    if (verbose || fail)
      std::printf("game %llu: %s %s %s (A) vs %s (B): diverges at update %zu (turn %u)%s\n  A: %s\n  B: %s\n",
                  (unsigned long long)g, species_name(species), FIELD_NAMES[size_t(s->field)],
                  s->value(s->a).c_str(), s->value(s->b).c_str(), d->update, d->turn,
                  fail ? ", FAIL: B still possible" : "", d->a_line.c_str(), d->b_line.c_str());
  }

  std::printf("\n%llu games (%llu swaps not buildable), %llu diverged, %llu failures\n", (unsigned long long)played,
              (unsigned long long)unbuilt, (unsigned long long)diverged, (unsigned long long)failures);
  for (size_t f = 0; f < 3; ++f)
    std::printf("  %-8s %5llu swaps, %5llu diverged\n", FIELD_NAMES[f],
                (unsigned long long)(per_field[f][0] + per_field[f][1]), (unsigned long long)per_field[f][1]);
  std::vector<std::pair<uint64_t, std::string>> sorted;
  for (const auto& [k, n] : by_key) sorted.push_back({n, k});
  std::sort(sorted.rbegin(), sorted.rend());
  std::printf("\nfirst differing observation, by field (count, example):\n");
  for (const auto& [n, k] : sorted) std::printf("  %5llu  %s\n         e.g. %s\n", (unsigned long long)n, k.c_str(), example[k].c_str());
  return failures ? 1 : 0;
}

// The stat keys' ability and item lists (model/stats_fine.hpp, ability_class
// and item_class) against hoenn: a key folds an ability or item to None
// when it doesn't act on that stat, so swapping it for its class must never
// change what the stat's evidence reads. On random battle states:
//   - a hit's damage before the roll, from the attacker's Atk or SpA key and
//     the defender's Def or SpD key, every ability and every item on each
//     side (the other side's ability and item random, so effects across
//     sides show up);
//   - the two Speeds GetWhoStrikesFirst compares, from the Spe key.
// Hits that matchup() stops (an immunity, Wonder Guard) have no damage line
// and are skipped, as are variants whose hit reads the other stat. Each ability or item whose value differs from its
// class's is reported with a count and one example.
//
//   check_stat_keys [STATES] [SEED]
#include "model/stats_fine.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>

#include "data/display.hpp"
#include "mechanics.hpp"
#include "helpers.hpp"

namespace {

std::mt19937_64 rng;

template <typename T> T pick(int n, int lo = 0) { return T(lo + int(rng() % uint64_t(n - lo))); }

void switch_in(hoenn::Side& side) {
  const hoenn::Pokemon& p = side.get(1);
  hoenn::ActivePokemon& a = side.active;
  a = hoenn::ActivePokemon{};
  a.stats = p.stats;
  a.species = p.species;
  a.types[0] = p.types[0];
  a.types[1] = p.types[1];
  a.ability = p.ability;
  for (int i = 0; i < 4; i++) a.moves[i] = p.moves[i];
}

hoenn::Status random_status() {
  switch (rng() % 6) {
  case 0: return hoenn::Status::brn();
  case 1: return hoenn::Status::par();
  case 2: return hoenn::Status::psn();
  case 3: return hoenn::Status::slp(2);
  default: return hoenn::Status::none();
  }
}

// A random battle state at turn 1 with both actives in, or none.
std::optional<hoenn::Battle> random_battle() {
  hoenn::helpers::Pokemon p[2];
  for (hoenn::helpers::Pokemon& x : p) {
    x.species = pick<hoenn::Species>(hoenn::SPECIES, 1);
    x.moves[0] = hoenn::Move::Tackle;
    x.ability = get(x.species).abilities[0];
    x.level = rng() % 4 ? 100 : uint8_t(1 + rng() % 100);
    x.nature = pick<hoenn::Nature>(hoenn::NATURES);
    for (uint16_t* s : {&x.ivs.hp, &x.ivs.atk, &x.ivs.def, &x.ivs.spe, &x.ivs.spa, &x.ivs.spd}) *s = uint16_t(rng() % 32);
  }
  std::optional<hoenn::Battle> b = hoenn::helpers::init_battle(rng(), std::span(&p[0], 1), std::span(&p[1], 1));
  if (!b) return b;
  b->turn = 1;
  for (hoenn::Side& s : b->sides) {
    switch_in(s);
    hoenn::Pokemon& m = s.get(1);
    m.ability = s.active.ability = pick<hoenn::Ability>(hoenn::ABILITIES);
    m.item = pick<hoenn::Item>(hoenn::ITEMS);
    m.status = random_status();
    if (rng() % 2) m.hp = uint16_t(1 + rng() % m.stats.hp);
    s.active.boosts.atk = int8_t(int(rng() % 13) - 6);
    s.active.boosts.def = int8_t(int(rng() % 13) - 6);
    s.active.boosts.spe = int8_t(int(rng() % 13) - 6);
    s.active.boosts.spa = int8_t(int(rng() % 13) - 6);
    s.active.boosts.spd = int8_t(int(rng() % 13) - 6);
    if (rng() % 4 == 0) s.conditions.reflect = 5;
    if (rng() % 4 == 0) s.conditions.light_screen = 5;
    s.active.volatiles.charged_up = rng() % 8 == 0;
    s.active.volatiles.mud_sport = rng() % 8 == 0;
    s.active.volatiles.water_sport = rng() % 8 == 0;
  }
  b->field.weather = pick<hoenn::Weather>(5);
  b->field.weather_turns = b->field.weather == hoenn::Weather::None ? 0 : 5;
  if (!b->valid()) return std::nullopt;
  return b;
}

// A damaging move with its table power and type, no crit.
hoenn::Hit random_hit() {
  for (;;) {
    const hoenn::Move m = pick<hoenn::Move>(hoenn::CARTRIDGE_MOVES, 1);
    if (get(m).bp <= 1 || m == hoenn::Move::BeatUp) continue;
    return hoenn::Hit::of(m);
  }
}

struct Report {
  uint64_t count = 0;
  std::string example;
};
std::map<std::string, Report> reports;
uint64_t compared = 0;

void report(const std::string& what, const std::string& example) {
  Report& r = reports[what];
  if (r.count++ == 0) r.example = example;
}

std::string name(hoenn::Ability a) { return a == hoenn::Ability::None ? "None" : std::string(hoenn::display::ABILITY_NAMES[uint8_t(a)]); }
std::string name(hoenn::Item i) { return i == hoenn::Item::None ? "None" : std::string(hoenn::display::ITEM_NAMES[uint8_t(i)]); }
std::string name(hoenn::Species s) { return std::string(hoenn::display::SPECIES_NAMES[uint16_t(s)]); }
const char* stat_name(birch::StatId s) {
  static const char* n[] = {"HP", "Atk", "Def", "Spe", "SpA", "SpD"};
  return n[uint8_t(s)];
}

// The hit the move makes in battle b: Weather Ball's type and power follow
// the effective weather, which an ability can change (hoenn's
// tests/cpp/check_damage.cpp, resolve).
hoenn::Hit resolve(const hoenn::Battle& b, hoenn::Hit h) {
  if (get(h.move).effect != hoenn::Effect::WeatherBall) return h;
  switch (hoenn::detail::effective_weather(b)) {
  case hoenn::Weather::Rain: h.type = hoenn::Type::Water; break;
  case hoenn::Weather::Sun: h.type = hoenn::Type::Fire; break;
  case hoenn::Weather::Sandstorm: h.type = hoenn::Type::Rock; break;
  case hoenn::Weather::Hail: h.type = hoenn::Type::Ice; break;
  case hoenn::Weather::None: return h;
  }
  h.power = uint16_t(h.power * 2);
  return h;
}

// The hit's damage, or UINT32_MAX when it doesn't land.
uint32_t hit_damage(const hoenn::Battle& b, hoenn::Hit h) {
  h = resolve(b, h);
  if (hoenn::matchup(b, hoenn::Player::P1, h) & hoenn::MoveResult::NO_EFFECT) return UINT32_MAX;
  return damage(b, hoenn::Player::P1, h);
}

void set_ability(hoenn::Battle& b, hoenn::Player p, hoenn::Ability a) { b.side(p).active.ability = b.side(p).get(1).ability = a; }

// Every ability and item on side p against its class for stat s, with
// value(b) what the stat's evidence reads.
template <typename F> void sweep(const hoenn::Battle& base, hoenn::Player p, birch::StatId s, const char* role, F value) {
  const hoenn::Species sp = base.side(p).get(1).species;
  for (uint8_t i = 0; i < hoenn::ABILITIES; ++i) {
    const hoenn::Ability a = hoenn::Ability(i), c = ability_class(s, a);
    if (a == c) continue;
    hoenn::Battle x = base, y = base;
    set_ability(x, p, a);
    set_ability(y, p, c);
    const uint32_t vx = value(x), vy = value(y);
    if (vx == UINT32_MAX || vy == UINT32_MAX) continue;
    ++compared;
    if (vx != vy)
      report(std::string(role) + " " + stat_name(s) + " ability " + name(a),
             name(sp) + ": " + std::to_string(vx) + " vs " + std::to_string(vy) + " as " + name(c));
  }
  for (uint8_t i = 0; i < hoenn::ITEMS; ++i) {
    const hoenn::Item it = hoenn::Item(i), c = item_class(s, it, sp);
    if (it == c) continue;
    hoenn::Battle x = base, y = base;
    x.side(p).get(1).item = it;
    y.side(p).get(1).item = c;
    const uint32_t vx = value(x), vy = value(y);
    if (vx == UINT32_MAX || vy == UINT32_MAX) continue;
    ++compared;
    if (vx != vy)
      report(std::string(role) + " " + stat_name(s) + " item " + name(it),
             name(sp) + ": " + std::to_string(vx) + " vs " + std::to_string(vy) + " as " + name(c));
  }
}

} // namespace

int main(int argc, char** argv) {
  const long states = argc > 1 ? std::atol(argv[1]) : 100000;
  rng.seed(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
  long built = 0;
  while (built < states) {
    const std::optional<hoenn::Battle> b = random_battle();
    if (!b) continue;
    ++built;
    // Weather Ball half the time, since the weather is where abilities reach
    // across stats.
    hoenn::Hit h = rng() % 2 ? random_hit() : hoenn::Hit::of(hoenn::Move::WeatherBall);
    h.crit = rng() % 4 == 0;
    const bool physical = resolve(*b, h).type < hoenn::Type::Mystery;
    // A variant whose hit reads the other stat (Weather Ball once the weather
    // changes) is that stat's evidence, not this one's.
    const auto dmg = [&](const hoenn::Battle& x) {
      return (resolve(x, h).type < hoenn::Type::Mystery) == physical ? hit_damage(x, h) : UINT32_MAX;
    };
    sweep(*b, hoenn::Player::P1, physical ? birch::StatId::Atk : birch::StatId::SpA, "attacker", dmg);
    sweep(*b, hoenn::Player::P2, physical ? birch::StatId::Def : birch::StatId::SpD, "defender", dmg);
    // The order reads both Speeds, and one side's ability can change the
    // other's (Cloud Nine against Swift Swim).
    const auto order = [](const hoenn::Battle& x) {
      return hoenn::detail::speed(x, hoenn::Player::P1) << 16 | hoenn::detail::speed(x, hoenn::Player::P2);
    };
    sweep(*b, hoenn::Player::P1, birch::StatId::Spe, "speed", order);
  }
  std::printf("%ld states, %llu comparisons\n", built, (unsigned long long)compared);
  for (const auto& [what, r] : reports)
    std::printf("  %-40s %8llu  e.g. %s\n", what.c_str(), (unsigned long long)r.count, r.example.c_str());
  std::printf(reports.empty() ? "ok\n" : "FAIL: %zu abilities or items act outside their class\n", reports.size());
  return reports.empty() ? 0 : 1;
}

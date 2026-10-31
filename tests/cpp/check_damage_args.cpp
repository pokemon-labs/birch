// Checks that model/damage_args.hpp's damage(DamageArgs) is hoenn's
// damage(battle, player, target, hit) on the arguments read off the battle
// (args_of below, which is what a caller resolves).
//
// Random self-play on teams/ou/. At every state the harness sees (each
// rolled hit's snapshot, mid-turn, and the battle after each update), for
// both players with both active Pokémon up: every move of the attacker with
// a nonzero table power, crit or not, the confusion self-hit, and MUTATIONS
// copies with random abilities, items (the species-gated ones on their
// species included), statuses, stages, weather, screens, volatiles, HP,
// powers and types. A copy hoenn calls invalid is skipped and counted.
//
//   g++ -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tests/cpp/check_damage_args.cpp
//   ./a.out [games [seed [teams dir]]]

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "hits.hpp"
#include "model/damage_args.hpp"
#include "model/stats_fine.hpp"
#include "showdown.hpp"

using birch::DamageArgs;
using birch::StatId;
using hoenn::Battle;
using hoenn::Player;

namespace {

constexpr int MUTATIONS = 8;

DamageArgs args_of(const Battle& b, Player player, Player target, const hoenn::Hit& hit) {
  const hoenn::Side& side = b.side(player);
  const hoenn::Side& foe_side = b.side(target);
  const hoenn::ActivePokemon& at = side.active;
  const hoenn::ActivePokemon& de = foe_side.active;
  const hoenn::Pokemon& am = side.get(1);
  const hoenn::Pokemon& dm = foe_side.get(1);

  DamageArgs a;
  a.move = hit.move;
  a.power = hit.power;
  a.type = hit.type;
  a.crit = hit.crit;
  const bool physical = a.physical();

  a.level = am.level;
  a.atk = physical ? at.stats.atk : at.stats.spa;
  a.atk_stage = physical ? at.boosts.atk : at.boosts.spa;
  a.atk_types = {at.types[0], at.types[1]};
  a.atk_ability = at.ability;
  a.atk_item = birch::item_class(physical ? StatId::Atk : StatId::SpA, am.item, at.species);
  a.atk_status = am.status;
  a.pinch = am.hp <= am.stats.hp / 3;
  a.charged_up = at.volatiles.charged_up;
  a.flash_fire = at.volatiles.flash_fire;

  a.def = physical ? de.stats.def : de.stats.spd;
  a.def_stage = physical ? de.boosts.def : de.boosts.spd;
  a.def_types = {de.types[0], de.types[1]};
  a.def_ability = de.ability;
  a.def_item = physical && de.volatiles.transformed
                   ? hoenn::Item::None
                   : birch::item_class(physical ? StatId::Def : StatId::SpD, dm.item, de.species);
  a.def_status = dm.status;
  a.def_kind = de.volatiles.kind;
  a.def_bouncing = de.volatiles.locked_move == hoenn::Move::Bounce;
  a.def_minimized = de.volatiles.minimized;

  a.weather = hoenn::detail::effective_weather(b);
  a.screen = target != player && (physical ? foe_side.conditions.reflect : foe_side.conditions.light_screen) != 0;
  for (const hoenn::Side& s : b.sides) {
    a.mud_sport += s.active.volatiles.mud_sport;
    a.water_sport += s.active.volatiles.water_sport;
  }
  return a;
}

struct Counts {
  uint64_t states = 0, compared = 0, mutated = 0, invalid = 0, failures = 0;
};

void compare(const Battle& b, Player player, Player target, const hoenn::Hit& hit, Counts& n) {
  if (target != player && (hoenn::matchup(b, player, hit) & hoenn::MoveResult::DOESNT_AFFECT_FOE)) return;
  const uint32_t want = hoenn::damage(b, player, target, hit);
  const uint32_t got = birch::damage(args_of(b, player, target, hit));
  n.compared++;
  if (got == want) return;
  if (++n.failures <= 20) {
    std::printf("FAIL turn %u: P%u's %s (power %u, type %u, crit %d)%s: hoenn %u, damage_args %u\n", b.turn,
                unsigned(player) + 1, hoenn::display::MOVE_NAMES[size_t(hit.move)].data(), hit.power,
                unsigned(hit.type), hit.crit, target == player ? " on itself" : "", want, got);
  }
}

// Every hit `player`'s active Pokémon can make in `b`.
void compare_all(const Battle& b, Player player, Counts& n) {
  for (const hoenn::MoveSlot& slot : b.side(player).active.moves) {
    if (slot.id == hoenn::Move::None || hoenn::get(slot.id).bp == 0) continue;
    for (const bool crit : {false, true}) {
      hoenn::Hit hit = hoenn::Hit::of(slot.id);
      hit.crit = crit;
      compare(b, player, hoenn::foe(player), hit, n);
    }
  }
  compare(b, player, player, hoenn::Hit::confusion(), n);
}

constexpr hoenn::Species GATED[] = {hoenn::Species::Marowak, hoenn::Species::Cubone, hoenn::Species::Pikachu,
                                    hoenn::Species::Clamperl, hoenn::Species::Latias, hoenn::Species::Latios,
                                    hoenn::Species::Ditto};
constexpr hoenn::Item GATED_ITEMS[] = {hoenn::Item::ThickClub,    hoenn::Item::LightBall,  hoenn::Item::DeepSeaTooth,
                                       hoenn::Item::DeepSeaScale, hoenn::Item::SoulDew,    hoenn::Item::MetalPowder,
                                       hoenn::Item::ChoiceBand,   hoenn::Item::SeaIncense};
constexpr hoenn::Ability KEY_ABILITIES[] = {
    hoenn::Ability::HugePower, hoenn::Ability::PurePower, hoenn::Ability::Guts,       hoenn::Ability::Hustle,
    hoenn::Ability::Overgrow,  hoenn::Ability::Blaze,     hoenn::Ability::Torrent,    hoenn::Ability::Swarm,
    hoenn::Ability::Plus,      hoenn::Ability::Minus,     hoenn::Ability::ThickFat,   hoenn::Ability::MarvelScale,
    hoenn::Ability::CloudNine, hoenn::Ability::AirLock};

void mutate(Battle& b, std::mt19937_64& rng) {
  auto coin = [&](int one_in) { return rng() % one_in == 0; };
  for (hoenn::Side& s : b.sides) {
    hoenn::ActivePokemon& a = s.active;
    hoenn::Pokemon& p = s.get(1);
    if (coin(4)) a.species = p.species = GATED[rng() % std::size(GATED)];
    if (coin(2)) a.ability = coin(2) ? KEY_ABILITIES[rng() % std::size(KEY_ABILITIES)]
                                     : hoenn::Ability(rng() % hoenn::ABILITIES);
    if (coin(2)) p.item = coin(2) ? GATED_ITEMS[rng() % std::size(GATED_ITEMS)] : hoenn::Item(rng() % hoenn::ITEMS);
    if (coin(2)) {
      const hoenn::Status statuses[] = {{}, hoenn::Status::brn(), hoenn::Status::par(), {hoenn::Status::PSN},
                                        {hoenn::Status::TOX}, {hoenn::Status::FRZ}, {2}};
      p.status = statuses[rng() % std::size(statuses)];
    }
    if (coin(2)) {
      for (int8_t* x : {&a.boosts.atk, &a.boosts.def, &a.boosts.spa, &a.boosts.spd}) *x = int8_t(int(rng() % 13) - 6);
    }
    if (coin(3)) p.hp = uint16_t(1 + rng() % p.stats.hp);
    if (coin(4)) {
      const hoenn::Move moves[] = {hoenn::Move::Fly, hoenn::Move::Bounce, hoenn::Move::Dig, hoenn::Move::Dive};
      const hoenn::Volatiles::Kind kinds[] = {hoenn::Volatiles::Kind::OnAir, hoenn::Volatiles::Kind::OnAir,
                                              hoenn::Volatiles::Kind::Underground, hoenn::Volatiles::Kind::Underwater};
      const size_t i = rng() % 4;
      a.volatiles.kind = kinds[i];
      a.volatiles.locked_move = moves[i];
      a.volatiles.lock = 1;
    }
    if (coin(4)) a.volatiles.minimized = !a.volatiles.minimized;
    if (coin(4)) a.volatiles.charged_up = !a.volatiles.charged_up;
    if (coin(4)) a.volatiles.flash_fire = !a.volatiles.flash_fire;
    if (coin(6)) a.volatiles.mud_sport = !a.volatiles.mud_sport;
    if (coin(6)) a.volatiles.water_sport = !a.volatiles.water_sport;
    if (coin(6)) a.volatiles.transformed = !a.volatiles.transformed;
    if (coin(3)) s.conditions.reflect = uint8_t(rng() % 6);
    if (coin(3)) s.conditions.light_screen = uint8_t(rng() % 6);
  }
  if (coin(2)) {
    b.field.weather = hoenn::Weather(rng() % 5);
    b.field.weather_turns = b.field.weather == hoenn::Weather::None ? 0 : uint8_t(rng() % 6);
    b.field.permanent = b.field.weather != hoenn::Weather::None && coin(2);
  }
}

void check_state(const Battle& b, std::mt19937_64& rng, Counts& n) {
  for (const hoenn::Side& s : b.sides) {
    if (s.active.species == hoenn::Species::None || s.get(1).hp == 0) return;
  }
  n.states++;
  for (const Player p : {Player::P1, Player::P2}) compare_all(b, p, n);
  for (int i = 0; i < MUTATIONS; i++) {
    Battle m = b;
    mutate(m, rng);
    if (!m.valid()) {
      n.invalid++;
      continue;
    }
    n.mutated++;
    for (const Player p : {Player::P1, Player::P2}) {
      compare_all(m, p, n);
      // A random power and type too: Hidden Power's, Weather Ball's and the
      // callbacks' reach.
      for (const hoenn::MoveSlot& slot : m.side(p).active.moves) {
        if (slot.id == hoenn::Move::None || hoenn::get(slot.id).bp == 0) continue;
        hoenn::Hit hit = hoenn::Hit::of(slot.id);
        hit.power = uint16_t(1 + rng() % 300);
        hit.type = hoenn::Type(rng() % hoenn::TYPES);
        hit.crit = rng() % 2;
        compare(m, p, hoenn::foe(p), hit, n);
      }
    }
  }
}

void play(const hoenn::harness::Team& t1, const hoenn::harness::Team& t2, uint64_t seed, std::mt19937_64& rng,
          Counts& n) {
  hoenn::harness::Game g(t1, t2, seed);
  hoenn::harness::Lines lines;
  hoenn::Result result = g.step(hoenn::Choice::pass(), hoenn::Choice::pass(), lines);
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> c1{}, c2{};
  while (!result.over()) {
    const uint8_t n1 = hoenn::choices(g.battle, Player::P1, result.p1(), c1);
    const uint8_t n2 = hoenn::choices(g.battle, Player::P2, result.p2(), c2);
    const hoenn::Choice x = c1[std::uniform_int_distribution<uint8_t>(0, n1 - 1)(rng)];
    const hoenn::Choice y = c2[std::uniform_int_distribution<uint8_t>(0, n2 - 1)(rng)];
    result = g.step(x, y, lines);
    for (const hoenn::harness::Snapshot& s : g.o.chance.probability.taken) check_state(s.battle, rng, n);
    check_state(g.battle, rng, n);
  }
}

} // namespace

int main(int argc, char** argv) {
  const uint64_t games = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 300;
  const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;
  const std::string dir = argc > 3 ? argv[3] : std::string(getenv("HOME")) + "/hoenn/teams/ou";

  std::vector<std::string> files;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    if (e.path().extension() == ".txt") files.push_back(e.path().string());
  }
  std::sort(files.begin(), files.end());
  std::vector<hoenn::harness::Team> teams;
  for (const std::string& file : files) {
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    hoenn::RNG parse_rng{0};
    for (const auto& t : hoenn::showdown::parse_teams(ss.str(), parse_rng)) {
      if (t.value) teams.push_back(t.value->pokemon);
    }
  }
  if (teams.empty()) {
    std::fprintf(stderr, "no teams in %s\n", dir.c_str());
    return 2;
  }

  std::mt19937_64 rng(seed);
  Counts n;
  for (uint64_t i = 0; i < games; i++) {
    const hoenn::harness::Team& t1 = teams[rng() % teams.size()];
    const hoenn::harness::Team& t2 = teams[rng() % teams.size()];
    play(t1, t2, rng() >> 1, rng, n);
  }
  std::printf("%llu games, %llu states (%llu mutated copies, %llu invalid skipped), %llu hits compared, %llu "
              "failures\n",
              (unsigned long long)games, (unsigned long long)n.states, (unsigned long long)n.mutated,
              (unsigned long long)n.invalid, (unsigned long long)n.compared, (unsigned long long)n.failures);
  return n.failures != 0;
}

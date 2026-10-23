// Inference-server designs, timed (draft, 2026-10-23). Many battles
// (battle_data.hpp) play random self-play on truly random teams; every
// decision goes through a batched "GPU": the batch's tokens and requests are
// copied into one upload buffer, then the thread sleeps GPU_MS (+ ITEM_US per
// decision), one batch at a time. The "policy" picks a legal choice at random
// after the batch returns.
//
// Designs:
//   pools P T   the battles split into P pools, stepped round-robin: a pool's
//               results are applied and its next batch gathered (T OpenMP
//               threads over its battles) while the other pools' batches are
//               on the GPU. P = 1 is the plain synchronous loop.
//   queue W S   W worker threads, each owning S sub-shards of battles: a
//               worker applies whichever sub-shard came back, gathers it, and
//               queues it. The GPU thread takes queued sub-shards until it has
//               MIN_BATCH decisions or TIMEOUT_US passed since the first
//               arrived (EnvPool's async mode).
//
//   g++-14 -std=c++20 -O2 -fopenmp -I ~/hoenn/src -I src -I tools tools/bench_server.cpp
//   ./a.out pools P T  BATTLES GPU_MS ITEM_US SECONDS [SEED]
//   ./a.out queue W S  BATTLES GPU_MS ITEM_US SECONDS MIN_BATCH TIMEOUT_US [SEED]

#include <omp.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "battle_data.hpp"
#include "helpers.hpp"
#include "random_team.hpp"

using namespace hoenn;
using birch::BattleData;
using birch::Token;
using Clock = std::chrono::steady_clock;

namespace {

struct Config {
  size_t battles = 1024;
  double gpu_ms = 5;
  double item_us = 0;
  double seconds = 10;
  size_t min_batch = 0;
  double timeout_us = 1000;
  uint64_t seed = 1;
};

struct Counters {
  std::atomic<uint64_t> decisions{0}, errors{0}, games{0}, updates{0}, batches{0}, tokens{0};
  std::atomic<uint64_t> gpu_ns{0};
};

// One decision on its way to the GPU and back.
struct Item {
  uint32_t battle;
  Player player;
  uint8_t n;
  std::array<Choice, MAX_CHOICES> options;
};

// A shard's battles and its batch: what one gather fills and one apply reads.
struct Shard {
  size_t begin = 0, end = 0;
  std::mt19937_64 rng;
  std::vector<Item> items;
  std::vector<Token> tokens;
  std::vector<int16_t> requests;
  std::vector<uint8_t> picks; // the "policy's" output, an index into options
};

struct Env {
  std::vector<BattleData> battles;
  Config cfg;
  Counters stats;
  std::mutex gpu;
  std::vector<uint8_t> upload; // the batch, contiguous, as it would go over PCIe
  Clock::time_point t0;        // after the battles start

  explicit Env(const Config& c) : battles(c.battles), cfg(c) {}
};

void start(BattleData& d, std::mt19937_64& rng) {
  const Team t1 = random_team(rng);
  const Team t2 = random_team(rng);
  d.reset(*helpers::init_battle(rng(), t1, t2));
}

// Hands out every request not yet asked in the shard's battles.
void gather(Env& env, Shard& s) {
  s.items.clear();
  s.tokens.clear();
  s.requests.clear();
  for (size_t b = s.begin; b < s.end; b++) {
    BattleData& d = env.battles[b];
    for (Player p : {Player::P1, Player::P2}) {
      const size_t i = size_t(p);
      if (d.asked[i] || !d.needs_choice(p)) continue;
      Item it{uint32_t(b), p, 0, {}};
      it.n = birch::choices(d.battle, d.request[i], p, it.options);
      s.tokens.insert(s.tokens.end(), d.chunk[i].begin(), d.chunk[i].end());
      d.chunk[i].clear();
      const size_t at = s.requests.size();
      s.requests.resize(at + birch::REQUEST_FIELDS);
      birch::encode(d.request[i], &s.requests[at]);
      d.asked[i] = true;
      s.items.push_back(it);
    }
  }
}

// Answers the shard's items with the policy's picks; finished battles restart.
void apply(Env& env, Shard& s) {
  uint64_t errors = 0, games = 0, updates = 0;
  for (size_t k = 0; k < s.items.size(); k++) {
    const Item& it = s.items[k];
    BattleData& d = env.battles[it.battle];
    d.asked[size_t(it.player)] = false;
    switch (d.choose(it.player, it.options[s.picks[k]])) {
    case BattleData::Error: errors++; break;
    case BattleData::Held: break;
    case BattleData::Advanced: updates++; break;
    case BattleData::Ended:
      updates++;
      games++;
      start(d, s.rng);
      break;
    }
  }
  env.stats.decisions += s.items.size();
  env.stats.errors += errors;
  env.stats.games += games;
  env.stats.updates += updates;
}

// The GPU: one batch at a time over the given shards. Picks at random.
void infer(Env& env, std::span<Shard*> shards) {
  std::lock_guard lock(env.gpu);
  const auto t0 = Clock::now();
  size_t items = 0, bytes = 0, tokens = 0;
  for (Shard* s : shards) {
    items += s->items.size();
    tokens += s->tokens.size();
    bytes += s->tokens.size() * sizeof(Token) + s->requests.size() * 2;
  }
  env.upload.resize(bytes);
  size_t at = 0;
  for (Shard* s : shards) {
    std::memcpy(env.upload.data() + at, s->tokens.data(), s->tokens.size() * sizeof(Token));
    at += s->tokens.size() * sizeof(Token);
    std::memcpy(env.upload.data() + at, s->requests.data(), s->requests.size() * 2);
    at += s->requests.size() * 2;
  }
  const auto work = std::chrono::duration<double, std::micro>(env.cfg.gpu_ms * 1000 +
                                                              env.cfg.item_us * double(items));
  std::this_thread::sleep_until(t0 + std::chrono::duration_cast<Clock::duration>(work));
  for (Shard* s : shards) {
    s->picks.resize(s->items.size());
    for (size_t k = 0; k < s->items.size(); k++) s->picks[k] = uint8_t(s->rng() % s->items[k].n);
  }
  env.stats.gpu_ns += uint64_t(std::chrono::nanoseconds(Clock::now() - t0).count());
  env.stats.batches++;
  env.stats.tokens += tokens;
}

std::vector<Shard> shards_of(size_t battles, size_t n, uint64_t seed) {
  std::vector<Shard> shards(n);
  for (size_t k = 0; k < n; k++) {
    shards[k].begin = battles * k / n;
    shards[k].end = battles * (k + 1) / n;
    shards[k].rng.seed(seed * 1000003 + k);
  }
  return shards;
}

void init(Env& env, std::vector<Shard>& shards) {
#pragma omp parallel for schedule(dynamic, 1)
  for (size_t k = 0; k < shards.size(); k++) {
    for (size_t b = shards[k].begin; b < shards[k].end; b++) start(env.battles[b], shards[k].rng);
  }
  env.t0 = Clock::now();
}

// P pools of T shards each, round-robin.
void run_pools(Env& env, size_t pools, size_t threads) {
  omp_set_num_threads(int(threads));
  std::vector<Shard> shards = shards_of(env.battles.size(), pools * threads, env.cfg.seed);
  init(env, shards);
  std::vector<std::vector<Shard*>> pool(pools);
  for (size_t k = 0; k < shards.size(); k++) pool[k / threads].push_back(&shards[k]);
  std::vector<std::future<void>> on_gpu(pools);
  const auto stop = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                       std::chrono::duration<double>(env.cfg.seconds));
  bool first = true;
  while (Clock::now() < stop) {
    for (size_t p = 0; p < pools; p++) {
      if (on_gpu[p].valid()) on_gpu[p].get();
      std::vector<Shard*>& ss = pool[p];
#pragma omp parallel for schedule(static, 1)
      for (size_t k = 0; k < ss.size(); k++) {
        if (!first) apply(env, *ss[k]);
        gather(env, *ss[k]);
      }
      on_gpu[p] = std::async(std::launch::async, [&env, &ss] { infer(env, ss); });
    }
    first = false;
  }
  for (auto& f : on_gpu) f.get();
}

// W workers, S sub-shards each, and a GPU thread batching what's queued.
void run_queue(Env& env, size_t workers, size_t subs) {
  std::vector<Shard> shards = shards_of(env.battles.size(), workers * subs, env.cfg.seed);
  omp_set_num_threads(int(workers));
  init(env, shards);

  std::mutex m;
  std::condition_variable to_gpu;
  std::deque<Shard*> queue;
  std::vector<std::deque<Shard*>> inbox(workers);
  std::vector<std::condition_variable> back(workers);
  std::atomic<bool> done{false};

  std::thread gpu([&] {
    std::vector<Shard*> batch;
    while (true) {
      std::unique_lock lock(m);
      to_gpu.wait(lock, [&] { return done || !queue.empty(); });
      if (done) break;
      // Wait for MIN_BATCH decisions, or TIMEOUT_US after the first arrived.
      const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                               std::chrono::duration<double, std::micro>(
                                                   env.cfg.timeout_us));
      const auto queued = [&] {
        size_t n = 0;
        for (Shard* s : queue) n += s->items.size();
        return n;
      };
      to_gpu.wait_until(lock, deadline, [&] { return done || queued() >= env.cfg.min_batch; });
      if (done) break;
      batch.assign(queue.begin(), queue.end());
      queue.clear();
      lock.unlock();
      infer(env, batch);
      lock.lock();
      for (Shard* s : batch) {
        const size_t w = size_t(s - shards.data()) / subs;
        inbox[w].push_back(s);
        back[w].notify_one();
      }
    }
  });

  std::vector<std::thread> pool;
  for (size_t w = 0; w < workers; w++) {
    pool.emplace_back([&, w] {
      {
        std::lock_guard lock(m);
        for (size_t k = 0; k < subs; k++) gather(env, shards[w * subs + k]);
        for (size_t k = 0; k < subs; k++) queue.push_back(&shards[w * subs + k]);
      }
      to_gpu.notify_one();
      while (true) {
        Shard* s;
        {
          std::unique_lock lock(m);
          back[w].wait(lock, [&] { return done || !inbox[w].empty(); });
          if (done) return;
          s = inbox[w].front();
          inbox[w].pop_front();
        }
        apply(env, *s);
        gather(env, *s);
        {
          std::lock_guard lock(m);
          queue.push_back(s);
        }
        to_gpu.notify_one();
      }
    });
  }
  std::this_thread::sleep_for(std::chrono::duration<double>(env.cfg.seconds));
  {
    std::lock_guard lock(m);
    done = true;
  }
  to_gpu.notify_all();
  for (auto& c : back) c.notify_all();
  gpu.join();
  for (auto& t : pool) t.join();
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 8) {
    std::fprintf(stderr,
                 "%s pools P T BATTLES GPU_MS ITEM_US SECONDS [SEED]\n"
                 "%s queue W S BATTLES GPU_MS ITEM_US SECONDS MIN_BATCH TIMEOUT_US [SEED]\n",
                 argv[0], argv[0]);
    return 1;
  }
  const std::string design = argv[1];
  const size_t a = std::strtoull(argv[2], nullptr, 10);
  const size_t b = std::strtoull(argv[3], nullptr, 10);
  Config cfg;
  cfg.battles = std::strtoull(argv[4], nullptr, 10);
  cfg.gpu_ms = std::strtod(argv[5], nullptr);
  cfg.item_us = std::strtod(argv[6], nullptr);
  cfg.seconds = std::strtod(argv[7], nullptr);
  int next = 8;
  if (design == "queue") {
    if (argc < 10) return 1;
    cfg.min_batch = std::strtoull(argv[8], nullptr, 10);
    cfg.timeout_us = std::strtod(argv[9], nullptr);
    next = 10;
  }
  if (argc > next) cfg.seed = std::strtoull(argv[next], nullptr, 10);
  if (cfg.battles < a * b) {
    std::fprintf(stderr, "need at least one battle per shard\n");
    return 1;
  }

  Env env(cfg);
  if (design == "pools") {
    run_pools(env, a, b);
  } else if (design == "queue") {
    run_queue(env, a, b);
  } else {
    return 1;
  }
  const double wall = std::chrono::duration<double>(Clock::now() - env.t0).count();
  const Counters& s = env.stats;
  std::printf("%s %zu %zu battles %zu gpu %.2fms+%.1fus/item: %.0f decisions/s, %.1f games/s, "
              "batch %.1f, gpu busy %.0f%%, errors %llu, %.1f tokens/decision\n",
              design.c_str(), a, b, cfg.battles, cfg.gpu_ms, cfg.item_us,
              double(s.decisions) / wall, double(s.games) / wall,
              s.batches ? double(s.decisions) / double(s.batches) : 0.0,
              100.0 * double(s.gpu_ns) / 1e9 / wall, (unsigned long long)s.errors,
              s.decisions ? double(s.tokens) / double(s.decisions) : 0.0);
}

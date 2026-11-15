// The release binary's bot (draft, 2026-11-09): python/play/showdown.py's
// accept and ladder modes, on one local Showdown server, with the baked net
// (src/infer/net.hpp) and teams (src/release/teams.hpp), single-threaded.
//
//   Bot bot(cfg, net, teams);
//   bot.run();   // returns when the connection closes; the caller reconnects
//
// What it does, as showdown.py with the chungus bot's settings:
//   - login: a name with a password gets the main login server's assertion
//     (src/net/login.hpp); one without first tries `/trn NAME,0,` with no
//     token (servers with noguestsecurity), then the assertion on
//     |nametaken|;
//   - accept: gen3ou challenges are accepted with a random baked team while
//     fewer than MAX_BATTLES run, other formats rejected;
//   - ladder: /search gen3ou with a random team, one game at a time,
//     LADDER_AGAIN seconds after each game and on login, again after
//     REFUSED_AGAIN seconds when a search is refused;
//   - /utm always sends pack(fingerprint(sets));
//   - a request is answered a uniform DELAY after it arrives (PLAY_FASTER
//     once the last P(win) was under FASTER_BELOW), at least SETTLE after
//     the room's last message; a one-choice request is answered by the
//     client's choice without the net (its tokens join the next decision);
//     the pick is sampled from the net's softmax (temperature 1);
//   - IDLE_TIMER seconds after our choice with no new request, /timer on;
//   - a room is left LEAVE_AFTER seconds after its game ends;
//   - if the client can't read a battle, the rest is "/choose default".

#pragma once

#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <regex>
#include <string>
#include <vector>

#include "client.hpp"
#include "infer/net.hpp"
#include "net/login.hpp"
#include "net/websocket.hpp"
#include "release/teams.hpp"

namespace birch::release {

using Clock = std::chrono::steady_clock;

inline constexpr const char* FORMAT = "gen3ou";
inline constexpr const char* USER_AGENT = "birch-pilot/0.1";
inline constexpr size_t MAX_BATTLES = 3;
inline constexpr double SETTLE = 0.5, DELAY[2] = {2, 5}, PLAY_FASTER[2] = {1, 2}, FASTER_BELOW = 0.1;
inline constexpr double IDLE_TIMER = 20, LEAVE_AFTER = 5, LADDER_AGAIN = 6, REFUSED_AGAIN = 60;

struct Config {
  int port = 8000;
  std::string name, password;
  bool ladder = false; // else accept
};

inline void say(const std::string& s) {
  const std::time_t t = std::time(nullptr);
  char buf[16];
  std::strftime(buf, sizeof buf, "%H:%M:%S", std::localtime(&t));
  std::printf("%s %s\n", buf, s.c_str());
  std::fflush(stdout);
}

class Bot {
 public:
  Bot(Config cfg, const infer::Net& net, const std::vector<Team>& teams)
      : cfg_(std::move(cfg)), net_(net), teams_(teams), rng_(std::random_device{}()) {}

  std::string url() const { return "ws://127.0.0.1:" + std::to_string(cfg_.port) + "/showdown/websocket"; }

  // Connects and plays until the connection closes. Throws on a failed
  // connection or a refused login.
  void run() {
    ws_ = std::make_unique<net::WebSocket>(net::WebSocket::connect(url(), USER_AGENT, 15000));
    say("connected to " + url());
    named_ = searching_ = tokenless_ = assertion_ = false;
    battles_.clear();
    requeue_.reset();
    while (!ws_->closed()) {
      const auto next = next_deadline();
      int wait = 1000;
      if (next) wait = int(std::clamp<long>(std::chrono::duration_cast<std::chrono::milliseconds>(*next - Clock::now()).count(), 0, 1000));
      if (std::optional<std::string> m = ws_->recv(wait)) message(*m);
      timers();
    }
    say("connection closed");
  }

 private:
  struct Battle {
    explicit Battle(const infer::Net& net) : session(net) {}
    Client client;
    infer::Session session;
    std::optional<std::string> request;
    Clock::time_point due{}, last_message{};
    std::optional<Clock::time_point> idle;
    bool broken = false, timer_on = false;
    double last_p_win = 1;
    int decisions = 0;
    std::string team;
  };

  Config cfg_;
  const infer::Net& net_;
  const std::vector<Team>& teams_;
  std::mt19937_64 rng_;
  std::unique_ptr<net::WebSocket> ws_;
  std::string challstr_;
  bool named_ = false, searching_ = false, tokenless_ = false, assertion_ = false;
  std::map<std::string, std::unique_ptr<Battle>> battles_;
  std::vector<std::pair<Clock::time_point, std::string>> leaves_;
  std::optional<Clock::time_point> requeue_;
  std::string next_team_; // the team the next battle gets (the last /utm)

  static Clock::time_point after(double s) {
    return Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
  }
  double uniform(const double r[2]) { return std::uniform_real_distribution<double>(r[0], r[1])(rng_); }

  void send(const std::string& room, const std::string& text) { ws_->send(room + "|" + text); }

  // A random baked team, sent with /utm in the fingerprint order.
  void send_team() {
    const Team& t = teams_[std::uniform_int_distribution<size_t>(0, teams_.size() - 1)(rng_)];
    next_team_ = t.name;
    send("", "/utm " + pack(fingerprint(t.sets)));
  }

  std::optional<Clock::time_point> next_deadline() const {
    std::optional<Clock::time_point> t = requeue_;
    auto take = [&](Clock::time_point x) { t = t ? std::min(*t, x) : x; };
    for (const auto& [room, b] : battles_) {
      if (b->request) take(std::max(b->due, b->last_message + std::chrono::milliseconds(int(SETTLE * 1000))));
      if (b->idle) take(*b->idle);
    }
    for (const auto& [when, room] : leaves_) take(when);
    return t;
  }

  void timers() {
    const auto now = Clock::now();
    for (auto& [room, b] : battles_) {
      if (b->request && now >= std::max(b->due, b->last_message + std::chrono::milliseconds(int(SETTLE * 1000)))) {
        decide(room, *b);
      }
      if (b->idle && now >= *b->idle) {
        b->idle.reset();
        if (!b->timer_on) {
          say(room + ": no request " + std::to_string(int(IDLE_TIMER)) + " s after our choice: timer on");
          send(room, "/timer on");
        }
      }
    }
    for (size_t i = 0; i < leaves_.size();) {
      if (now >= leaves_[i].first) {
        send("", "/leave " + leaves_[i].second);
        leaves_.erase(leaves_.begin() + long(i));
      } else {
        i++;
      }
    }
    if (requeue_ && now >= *requeue_) {
      requeue_.reset();
      queue();
    }
  }

  void queue() {
    if (!cfg_.ladder || !named_ || searching_ || !battles_.empty()) return;
    send_team();
    say("ladder: searching " + std::string(FORMAT) + " with " + next_team_);
    send("", std::string("/search ") + FORMAT);
  }

  void message(const std::string& text) {
    if (text.starts_with('>')) {
      const size_t nl = text.find('\n');
      const std::string room = text.substr(1, nl == std::string::npos ? std::string::npos : nl - 1);
      if (room.starts_with("battle-")) room_message(room, nl == std::string::npos ? "" : text.substr(nl + 1));
      return;
    }
    size_t at = 0;
    while (at <= text.size()) {
      const size_t nl = std::min(text.find('\n', at), text.size());
      const std::string line = text.substr(at, nl - at);
      at = nl + 1;
      if (line.starts_with('|')) global(line);
    }
  }

  static std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> p;
    size_t at = 0;
    while (true) {
      const size_t bar = line.find('|', at);
      p.push_back(line.substr(at, bar == std::string::npos ? std::string::npos : bar - at));
      if (bar == std::string::npos) return p;
      at = bar + 1;
    }
  }
  static std::string rest(const std::vector<std::string>& p, size_t from) {
    std::string s;
    for (size_t i = from; i < p.size(); i++) s += (i > from ? "|" : "") + p[i];
    return s;
  }

  void global(const std::string& line) {
    const std::vector<std::string> p = split(line);
    const std::string tag = p.size() > 1 ? p[1] : "";
    if (tag == "challstr") {
      challstr_ = rest(p, 2);
      if (cfg_.password.empty()) {
        tokenless_ = true;
        send("", "/trn " + cfg_.name + ",0,");
      } else {
        login_with_assertion();
      }
    } else if (tag == "nametaken") {
      if (tokenless_ && !assertion_) {
        login_with_assertion(); // the server wants a token
      } else {
        throw std::runtime_error("login refused: " + rest(p, 2));
      }
    } else if (tag == "updateuser" && p.size() > 3) {
      const bool was = named_;
      named_ = p[3] == "1";
      if (named_ && !was) {
        say("logged in as " + p[2]);
        if (cfg_.ladder) requeue_ = after(2);
      }
    } else if (tag == "updatesearch" && p.size() > 2 && !p[2].empty()) {
      const json::Value v = json::parse(p[2]);
      const json::Value& s = v["searching"];
      searching_ = s.type == json::Value::Array ? s.size() > 0 : s.boolean;
    } else if (tag == "updatechallenges" && p.size() > 2) {
      const json::Value v = json::parse(rest(p, 2));
      for (const auto& [user, fmt] : v["challengesFrom"].object) challenged(user, fmt.string);
    } else if (tag == "popup") {
      say("popup: " + rest(p, 2).substr(0, 300));
      if (cfg_.ladder && !searching_ && battles_.empty() && !requeue_) requeue_ = after(REFUSED_AGAIN);
    }
  }

  void login_with_assertion() {
    assertion_ = true;
    const std::string a = net::login(cfg_.name, cfg_.password, challstr_, USER_AGENT);
    send("", "/trn " + cfg_.name + ",0," + a);
  }

  void challenged(const std::string& user, const std::string& fmt) {
    if (!named_) return;
    if (cfg_.ladder || net::to_id(fmt) != FORMAT || battles_.size() >= MAX_BATTLES) {
      say("rejecting " + user + " (" + fmt + ")");
      send("", "/reject " + user);
      return;
    }
    send_team();
    say("accepting " + user + " with " + next_team_);
    send("", "/accept " + user);
  }

  void room_message(const std::string& room, const std::string& body) {
    auto it = battles_.find(room);
    if (it == battles_.end()) {
      if (body.find("|init|battle") == std::string::npos) return; // a battle we left
      it = battles_.emplace(room, std::make_unique<Battle>(net_)).first;
      it->second->team = next_team_;
      searching_ = false;
      say(room + ": battle, team " + next_team_);
    }
    Battle& b = *it->second;
    b.last_message = Clock::now();
    bool end = false;
    std::string result;
    size_t at = 0;
    while (at <= body.size()) {
      const size_t nl = std::min(body.find('\n', at), body.size());
      const std::string line = body.substr(at, nl - at);
      at = nl + 1;
      if (line.starts_with("|request|")) {
        b.request = line.substr(9);
        b.idle.reset();
        b.due = after(uniform(b.last_p_win < FASTER_BELOW ? PLAY_FASTER : DELAY));
      } else if (line.starts_with("|inactive|")) {
        static const std::regex on("timer is (now )?on", std::regex::icase), off("timer is (now )?off", std::regex::icase);
        if (std::regex_search(line, on)) b.timer_on = true;
        if (std::regex_search(line, off)) b.timer_on = false;
      } else if (line.starts_with("|error|")) {
        say(room + ": " + line);
      }
      if (line.starts_with("|win|") || line == "|tie" || line.starts_with("|tie|") || line == "|deinit" ||
          line.starts_with("|deinit|")) {
        end = true;
        result = line.starts_with("|win|") ? (net::to_id(line.substr(5)) == net::to_id(cfg_.name) ? "win" : "loss")
                 : line.starts_with("|tie") ? "tie"
                                            : "expired";
      }
    }
    if (!b.broken) {
      try {
        b.client.feed(body);
        b.client.unknown.clear();
      } catch (const std::exception& e) {
        fail(room, b, "feed", e);
      }
    }
    if (end) {
      say(room + ": ended, " + result + " after " + std::to_string(b.decisions) + " decisions");
      battles_.erase(it);
      leaves_.emplace_back(after(LEAVE_AFTER), room);
      if (cfg_.ladder) requeue_ = after(LADDER_AGAIN);
    }
  }

  void fail(const std::string& room, Battle& b, const char* where, const std::exception& e) {
    if (!b.broken) say(room + ": client failed in " + where + ", playing on with /choose default: " + e.what());
    b.broken = true;
  }

  void choose(const std::string& room, Battle& b, const std::string& cmd) {
    send(room, cmd);
    b.idle = after(IDLE_TIMER);
  }

  void decide(const std::string& room, Battle& b) {
    const std::string text = *b.request;
    b.request.reset();
    if (!b.broken) {
      try {
        if (!b.client.request(text)) return; // a wait
        if (b.client.n == 1) {
          choose(room, b, b.client.choice(0));
          return;
        }
        const std::array<int16_t, STATE_FIELDS> state = b.client.state();
        uint8_t choices[infer::CHOICES] = {};
        for (uint8_t i = 0; i < b.client.n; i++) choices[i] = b.client.options[i].bits;
        const infer::Output o =
            b.session.decide(b.client.tokens, b.client.fields.data(), state.data(), choices, b.client.n);
        b.client.tokens.clear();
        std::vector<double> prob(b.client.n);
        const float top = *std::max_element(o.logits.begin(), o.logits.begin() + b.client.n);
        for (uint8_t i = 0; i < b.client.n; i++) prob[i] = std::exp(double(o.logits[i] - top));
        const size_t pick = std::discrete_distribution<size_t>(prob.begin(), prob.end())(rng_);
        const float vtop = std::max({o.value[0], o.value[1], o.value[2]});
        double v[3], vs = 0;
        for (int k = 0; k < 3; k++) vs += v[k] = std::exp(double(o.value[k] - vtop));
        b.last_p_win = (v[2] + v[1] / 2) / vs;
        b.decisions++;
        choose(room, b, b.client.choice(uint8_t(pick)));
        return;
      } catch (const std::exception& e) {
        fail(room, b, "request", e);
      }
    }
    if (text.find("\"wait\":true") != std::string::npos) return;
    std::smatch m;
    static const std::regex rqid("\"rqid\":(\\d+)");
    choose(room, b, std::regex_search(text, m, rqid) ? "/choose default|" + m[1].str() : "/choose default");
  }
};

} // namespace birch::release

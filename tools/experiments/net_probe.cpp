// The network layer against a real Showdown server (src/net/, 2026-11-09):
// connects, prints the first messages, logs in when NAME is given (PASS for a
// registered name, else none), waits for |updateuser| and prints whether it
// is named, then closes. Exit 0 when connected (and named, if NAME).
//
//   net_probe [ws URL] [seconds]     NAME, PASS from the environment
//   default wss://sim3.psim.us/showdown/websocket, 20 s
#include "net/login.hpp"
#include "net/websocket.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
  using namespace birch::net;
  std::string url = argc > 1 ? argv[1] : "wss://sim3.psim.us/showdown/websocket";
  int secs = argc > 2 ? std::atoi(argv[2]) : 20;
  const char* name = std::getenv("NAME");
  const char* pass = std::getenv("PASS");
  const std::string ua = "birch-bot/0.1";
  try {
    auto t0 = std::chrono::steady_clock::now();
    auto ws = WebSocket::connect(url, ua, 15000);
    printf("connected to %s\n", url.c_str());
    auto deadline = t0 + std::chrono::seconds(secs);
    bool challstr = false, named = !name;
    int shown = 0;
    while (std::chrono::steady_clock::now() < deadline && !(challstr && named)) {
      auto m = ws.recv(1000);
      if (!m) {
        if (ws.closed()) { printf("closed: %d %s\n", ws.close_code(), ws.close_text().c_str()); break; }
        continue;
      }
      if (shown++ < 6) printf("<< %.160s%s\n", m->c_str(), m->size() > 160 ? " ..." : "");
      for (size_t at = 0; at < m->size();) {
        size_t e = m->find('\n', at);
        std::string_view line = std::string_view(*m).substr(at, e == std::string::npos ? std::string::npos : e - at);
        at = e == std::string::npos ? m->size() : e + 1;
        if (line.rfind("|challstr|", 0) == 0) {
          challstr = true;
          printf("challstr (%zu bytes)\n", line.size() - 10);
          if (name) {
            std::string a = login(name, pass ? pass : "", std::string(line.substr(10)), ua);
            printf("assertion (%zu bytes); /trn\n", a.size());
            ws.send("|/trn " + std::string(name) + ",0," + a);
          }
        } else if (line.rfind("|updateuser|", 0) == 0) {
          printf("%.*s\n", int(line.size()), line.data());
          if (name && line.find("|1|") != std::string_view::npos) named = true;
        } else if (line.rfind("|nametaken|", 0) == 0) {
          printf("%.*s\n", int(line.size()), line.data());
        }
      }
    }
    ws.close();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%s in %.1f s\n", challstr && named ? "ok" : "FAILED", s);
    return challstr && named ? 0 : 1;
  } catch (const std::exception& e) {
    printf("error: %s\n", e.what());
    return 1;
  }
}

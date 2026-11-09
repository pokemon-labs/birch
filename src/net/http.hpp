// One HTTP/1.1 request over a fresh connection (2026-11-09): the Showdown
// login POST (conn.hpp, frame.hpp's HttpParser). Connection: close, so the
// body ends at the close if it has no length.
//
//   auto r = post_form("https://play.pokemonshowdown.com/api/login",
//                      {{"name", n}, {"pass", p}, {"challstr", c}}, "birch-bot/0.1");
//   r.status, r.body
//
// Skipped: redirects (a 3xx is returned as is), keep-alive, compression
// (none is asked for).

#pragma once

#include <string>
#include <utility>
#include <vector>

#include "net/conn.hpp"
#include "net/frame.hpp"

namespace birch::net {

struct HttpResponse {
  int status = 0;
  std::string body;
};

inline HttpResponse post_form(const std::string& url, const std::vector<std::pair<std::string, std::string>>& fields,
                              const std::string& user_agent, int timeout_ms = 30000) {
  auto u = parse_url(url);
  if (!u || u->websocket) throw std::runtime_error("not an http(s) URL: " + url);
  std::string body = form_encode(fields);
  std::string req = "POST " + u->path + " HTTP/1.1\r\nHost: " + host_header(*u) + "\r\nUser-Agent: " + user_agent +
                    "\r\nAccept: */*\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
  Conn c = Conn::open(*u, timeout_ms);
  c.write(req, timeout_ms);
  HttpParser p;
  char buf[16384];
  auto deadline = Conn::clock::now() + std::chrono::milliseconds(timeout_ms);
  while (!p.done()) {
    int left = int(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Conn::clock::now()).count());
    if (left <= 0) throw std::runtime_error("HTTP response timed out: " + url);
    long n = c.read(buf, sizeof buf, left);
    if (n < 0) {
      if (!p.finish()) throw std::runtime_error("HTTP response: " + p.error() + ": " + url);
      break;
    }
    if (n > 0 && !p.feed(std::string_view(buf, size_t(n)))) throw std::runtime_error("HTTP response: " + p.error());
  }
  return {p.status(), p.body()};
}

}  // namespace birch::net

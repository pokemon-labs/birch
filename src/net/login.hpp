// Showdown's login (2026-11-09), as python/play/showdown.py's `login`: the
// assertion for `/trn NAME,0,ASSERTION` from the server's |challstr|.
//
//   std::string a = birch::net::login(name, password, challstr, user_agent);
//
// With a password, POST name/pass/challstr to the login server's api/login
// (a JSON reply after a "]"); without one (an unregistered name), action.php's
// getassertion, whose reply is the assertion itself, ";" when the name is
// registered, ";;why" on failure. Throws std::runtime_error with the reply's
// start when there is no assertion. Cloudflare refuses some User-Agents
// (error 1010), so send a plain one.

#pragma once

#include <cctype>
#include <string>

#include "../tools/json.hpp"  // hoenn's tools/json.hpp, through hoenn's src/ on the include path
#include "net/http.hpp"

namespace birch::net {

inline constexpr const char* login_url = "https://play.pokemonshowdown.com/api/login";
inline constexpr const char* assertion_url = "https://play.pokemonshowdown.com/~~showdown/action.php";

inline std::string to_id(std::string_view s) {
  std::string o;
  for (unsigned char c : s)
    if (std::isalnum(c)) o += char(std::tolower(c));
  return o;
}

inline std::string login(const std::string& name, const std::string& password, const std::string& challstr,
                         const std::string& user_agent) {
  auto head = [](const std::string& s) { return s.substr(0, 300); };
  if (password.empty()) {
    auto r = post_form(assertion_url, {{"act", "getassertion"}, {"userid", to_id(name)}, {"challstr", challstr}},
                       user_agent);
    std::string t(trim(r.body));
    while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
    if (r.status != 200 || t.empty() || t[0] == ';')
      throw std::runtime_error("login failed (HTTP " + std::to_string(r.status) + "): " + head(t));
    return t;
  }
  auto r = post_form(login_url, {{"name", name}, {"pass", password}, {"challstr", challstr}}, user_agent);
  std::string_view body = r.body;
  if (!body.empty() && body[0] == ']') body.remove_prefix(1);
  std::string assertion;
  try {
    auto j = json::parse(body);
    if (j["assertion"].type == json::Value::String) assertion = j["assertion"].string;
  } catch (const std::exception&) {
  }
  if (r.status != 200 || assertion.empty() || assertion.rfind(";;", 0) == 0)
    throw std::runtime_error("login failed (HTTP " + std::to_string(r.status) + "): " + head(r.body));
  return assertion;
}

}  // namespace birch::net

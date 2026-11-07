"""How many bots are in a Showdown ladder's top 500, from the box:

    python tools/box/ladder_bots.py gen1ou

The ladder's users come from pokemonshowdown.com/ladder/{format}.json; a user
is a bot iff /users/{userid}.json has group 10. A user with no page (404,
likely unregistered) has no group and is counted under None.
"""

import collections
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

fmt = sys.argv[1]
H = {"User-Agent": "ladder-stats/0.1"}
def get(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=20) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (404,): return e.code, ""
            err = e
        except Exception as e:
            err = e
        time.sleep(2 * (i + 1))
    return None, repr(err)
st, body = get(f"https://pokemonshowdown.com/ladder/{fmt}.json")
print("ladder", st, len(body), body[:200].replace("\n", " "), flush=True)
d = json.loads(body)
top = d["toplist"] if isinstance(d, dict) else d
print("rows", len(top), "keys", list(top[0])[:8], flush=True)
groups = collections.Counter(); bots = []; fails = []
for i, row in enumerate(top[:500], 1):
    uid = row["userid"]
    st, b = get("https://pokemonshowdown.com/users/" + urllib.parse.quote(uid) + ".json")
    g = None
    if st == 200:
        try: g = json.loads(b).get("group")
        except Exception: fails.append((uid, "badjson"))
    else: fails.append((uid, st))
    groups[g] += 1
    if g == 10: bots.append((i, row.get("username"), round(row.get("elo", 0))))
    if i % 50 == 0: print(i, "bots", len(bots), "fails", len(fails), flush=True)
    time.sleep(0.25)
print("groups", dict(groups)); print("bots", len(bots)); print(*bots, sep="\n"); print("fails", fails[:20], len(fails))

"""showdown.py's client-failure path (2026-11-16): a battle whose client
fails is counted, reported on the control port as `client_failed`, written
once to its jsonl, and under --ladder stops new searches until `ladder`."""

import asyncio
import io
import json
import types

from birch.play import showdown


def fake_bot(ladder=True, searching=False):
    bot = showdown.Bot.__new__(showdown.Bot)
    bot.args = types.SimpleNamespace(ladder=ladder)
    bot.client_failures, bot.ladder_halted = 0, False
    bot.searching, bot.requeue, bot.named, bot.battles, bot.games_left = searching, None, True, {}, None
    bot.sent, bot.events, bot.queued = [], [], []
    bot.send = lambda room, text: bot.sent.append(text)
    bot.emit = lambda event, **f: bot.events.append(dict(event=event, **f))
    bot.queue_later = lambda s: bot.queued.append(s)
    return bot


def fake_battle(bot):
    b = showdown.Battle.__new__(showdown.Battle)
    b.bot, b.room, b.broken, b.out = bot, "battle-gen3ou-1", False, io.StringIO()
    return b


def test_failure_halts_ladder_and_resumes():
    bot = fake_bot(searching=True)
    b = fake_battle(bot)
    b.fail("feed", ValueError("a line it doesn't know"))
    b.fail("request", ValueError("again"))  # the same battle: counted and written once
    assert b.broken and bot.client_failures == 1 and bot.ladder_halted
    assert [e["event"] for e in bot.events] == ["client_failed"]
    assert bot.events[0]["where"] == "feed" and bot.events[0]["room"] == b.room
    assert bot.sent == ["/cancelsearch"]
    assert len(b.out.getvalue().splitlines()) == 1 and json.loads(b.out.getvalue())["error"] == "feed"
    bot.searching = False
    bot.queue()  # halted: no /utm, no /search
    assert bot.sent == ["/cancelsearch"]
    assert asyncio.run(_control(bot, {"cmd": "ladder"})) == dict(ladder_halted=False, client_failures=1)
    assert bot.queued == [1]


def test_failure_without_ladder_only_counts():
    bot = fake_bot(ladder=False)
    fake_battle(bot).fail("feed", ValueError("x"))
    assert bot.client_failures == 1 and not bot.ladder_halted and bot.sent == []


async def _control(bot, c):
    r = bot.control(c)
    return await r if asyncio.iscoroutine(r) else r


if __name__ == "__main__":
    test_failure_halts_ladder_and_resumes()
    test_failure_without_ladder_only_counts()
    print("ok")

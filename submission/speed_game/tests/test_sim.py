"""Checks of the price curve, the simulator, the speed search, and that a live game replays exactly.

    python -m speed_game.tests.test_sim      (from the repo root)
"""

import asyncio
import itertools
import random

from speed_game.game import TIERS, Game
from speed_game.pricing import R, price_multiple
from speed_game.pricing import h100_curve
from speed_game.sim import Message, best, cheapest_within, compare, compare_same_time, search, simulate

BASE = 6.0


def test_price_curve_matches_the_project_fit():
    assert abs(R - 1.4533) < 1e-3                       # r = 1.45 for the LithosAI offers
    assert abs(price_multiple(1.0) - 1.0) < 1e-12
    assert 0.7 < price_multiple(0.5) < 0.8 and 2.1 < price_multiple(1.8) < 2.4


def game(seed=0):
    rng = random.Random(seed)
    return [Message(a, i, rng.randint(80, 240), rng.uniform(8, 40), rng.uniform(2, 12))
            for a in ("sf", "nyc", "chi") for i in range(3)]


def test_replay_by_hand():
    msgs = [Message("a", i, 100, 20.0) for i in range(2)] + [Message("b", i, 50, 20.0) for i in range(2)]
    run = simulate(msgs, {(x, i): 10.0 for x in "ab" for i in range(2)}, 10.0)
    # b0 arrives at 5 s, a0 at 10 s. Human: b0 5-25, a0 25-45; b1 starts 25, arrives 30; a1 starts 45, arrives 55
    assert [(r["agent"], r["idx"], r["start"], r["end"]) for r in run.reviews] == \
        [("b", 0, 5, 25), ("a", 0, 25, 45), ("b", 1, 45, 65), ("a", 1, 65, 85)]


def test_tool_time_is_fixed():
    msgs = [Message("a", 0, 100, 10.0, fixed_s=7.0), Message("a", 1, 100, 10.0, fixed_s=7.0)]
    for speed in (5.0, 20.0):
        run = simulate(msgs, {("a", 0): speed, ("a", 1): speed}, speed)
        assert [o["end"] - o["start"] for o in run.outputs] == [100 / speed + 7.0] * 2


def test_fast_search_agrees_with_full_replay():
    msgs = game(1)
    found = search(msgs, BASE, TIERS)
    assert len(found) == len(TIERS) ** 9
    for r in random.Random(2).sample(found, 50):
        m = simulate(msgs, {k: t * BASE for k, t in zip(r["keys"], r["tiers"])}, BASE).metrics()
        assert abs(m["total_s"] - r["time"]) < 1e-9 and abs(m["cost_units"] - r["cost_units"]) < 1e-6


def test_best_trades_time_for_cost():
    found = search(game(3), BASE, TIERS)
    cheapest = best(found, 100.0, 100.0, w=0.0)
    assert set(cheapest["tiers"]) == {min(TIERS)}                       # w = 0: everything at the slowest tier
    fastest = best(found, 100.0, 100.0, w=1e9)
    assert fastest["time"] == min(r["time"] for r in found)             # huge w: the shortest possible game,
    assert fastest["cost_units"] == min(r["cost_units"] for r in found if r["time"] == fastest["time"])  # cheapest such
    times = [best(found, 100.0, 100.0, w)["time"] for w in (0.0, 0.2, 1.0, 1e9)]
    assert times == sorted(times, reverse=True)                         # more weight on time: never slower


def test_compare_reports_player_optimal_and_1x():
    res = compare(game(4), BASE, {(a, i): 1.8 * BASE for a in ("sf", "nyc", "chi") for i in (1, 2)}, TIERS)
    m = res["metrics"]
    assert set(m) == {"player", "optimal", "all_1x"}
    J = lambda x: x["cost_units"] / m["all_1x"]["cost_units"] + res["w"] * x["total_s"] / m["all_1x"]["total_s"]
    assert J(m["optimal"]) <= J(m["player"]) + 1e-12 and J(m["optimal"]) <= J(m["all_1x"]) + 1e-12


def test_cheapest_within_matches_brute_force():
    """The parallel same-finish search agrees with replaying every combination one by one."""
    curve = h100_curve()
    tiers = [sp for sp, _ in curve.points]
    rng = random.Random(7)
    msgs = [Message(a, i, rng.randint(500, 4000), rng.uniform(10, 40), 3.0) for a, n in (("x", 3), ("y", 2), ("z", 1))
            for i in range(n)]
    keys = [(m.agent, m.idx) for m in msgs]
    base = 144.0
    limit = simulate(msgs, {k: base for k in keys}, base, curve=curve).metrics()["total_s"]
    got = cheapest_within(msgs, base, tiers, curve, {"lim": limit}, workers=2)["lim"]
    brute = min((r["cost_units"], r["total_s"]) for combo in itertools.product(tiers, repeat=len(keys))
                for r in [simulate(msgs, {k: t * base for k, t in zip(keys, combo)}, base, curve=curve).metrics()]
                if r["total_s"] <= limit + 1e-6)
    assert abs(got["cost_units"] - brute[0]) < 1e-6 and got["time"] <= limit + 1e-6


def test_same_time_never_slower_or_dearer_than_all_1x():
    curve = h100_curve()
    tiers = [sp for sp, _ in curve.points]
    rng = random.Random(8)
    msgs = [Message(a, i, rng.randint(1000, 4000), rng.uniform(10, 40), 3.0) for a, n in (("x", 3), ("y", 2), ("z", 2))
            for i in range(n)]
    res = compare_same_time(msgs, 144.0, {}, tiers, curve, workers=2)
    m = res["metrics"]
    assert m["optimal"]["total_s"] <= m["all_1x"]["total_s"] + 1e-6
    assert m["optimal"]["cost_units"] <= m["all_1x"]["cost_units"] + 1e-6
    for f in res["frontier"]:
        assert f["best_total_s"] <= f["total_s"] + 1e-6 and f["best_cost_units"] <= f["cost_units"] + 1e-6


def _play_live(scenario: str):
    """Play a whole game on a 200x clock with a bot, then check sim.py reproduces its timeline."""
    async def play():
        events: list[dict] = []
        g = Game(None, events.append, time_scale=200.0, scenario=scenario)
        rng = random.Random(3)
        g.start()
        while g.results is None:
            await asyncio.sleep(0.001)
            cur = g.current
            if cur is None:
                continue
            think = rng.uniform(5, 40)                   # game seconds spent on this answer
            await asyncio.sleep(max(0.0, cur["start"] + think - g.now()) / g.time_scale)
            g.reply(cur["agent"], cur["idx"], f"answer {cur['idx']}", rng.choice(g.tiers))
        return g, events

    g, events = asyncio.run(play())
    played = [(e["agent"], e["idx"]) for e in events if e["type"] == "replied"]
    replay = g.results["runs"]["player"]["reviews"]
    assert len(played) == 9 and [(r["agent"], r["idx"]) for r in replay] == played    # same answer order
    assert g.results["scenario"] == scenario and g.results["price"]["name"] == g.scenario["curve"].name
    for r, t in zip(replay, [e["now"] for e in events if e["type"] == "replied"]):
        assert abs(r["end"] - t) < 0.5, (r, t)                               # same times, to timer jitter
    assert abs(g.results["metrics"]["player"]["total_s"] - g.results["played_total_s"]) < 0.5
    return played


def test_live_city_game_replays_exactly():
    _play_live("cities")


def test_live_app_game_replays_exactly():
    played = _play_live("app")
    assert sum(a == "backend" for a, _ in played) == 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("OK")


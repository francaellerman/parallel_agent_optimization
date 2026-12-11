"""Play a whole game through the server's WebSocket, like the page does (end-to-end test).

Start a server on a fast clock, then run the bot:
    python -m speed_game.server --port 8091 --time-scale 20 --log-dir /tmp/sg &
    python -m speed_game.tests.play_bot ws://127.0.0.1:8091/ws [cities|app]

The bot answers each of the 9 questions after a random 8-40 game seconds and picks a random
speed tier, then prints the comparison and checks it is consistent.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys

import websockets


async def main(url: str, scenario: str = "cities", seed: int = 0) -> None:
    rng = random.Random(seed)
    async with websockets.connect(url, max_size=None) as ws:
        snap = json.loads(await ws.recv())
        scale, tiers = snap["time_scale"], snap["tiers"]
        await ws.send(json.dumps({"type": "reset"}))
        await ws.send(json.dumps({"type": "start", "scenario": scenario}))
        results, answered = None, 0
        while results is None:
            ev = json.loads(await asyncio.wait_for(ws.recv(), 120))
            if ev["type"] == "error":
                raise RuntimeError(ev["message"])
            if ev["type"] == "snapshot":
                tiers = ev["tiers"]                             # each game has its own speeds
            if ev["type"] == "current":
                cur = ev["current"]
                think = rng.uniform(8, 40)                      # game seconds
                wait = max(0.0, cur["start"] + think - ev["now"]) / scale
                await asyncio.sleep(wait)
                await ws.send(json.dumps({"type": "reply", "agent": cur["agent"], "idx": cur["idx"],
                                          "text": f"My answer number {answered + 1}.", "tier": rng.choice(tiers)}))
                answered += 1
            elif ev["type"] == "results":
                results = ev["results"]

    m, sv = results["metrics"], results["savings_vs_player"]
    print(f"{results['scenario']}: answered {answered} questions; searched {results['combinations']} speed combinations")
    for k in ("player", "optimal", "all_1x"):
        x = m[k]
        print(f"{k:>8}: total {x['total_s']:6.0f} s, human idle {x['human_idle_s']:5.0f} s, questions waiting "
              f"{x['agent_wait_s']:5.0f} s, avg speed {x['mean_speed']:5.1f} tok/s, ${x['dollars_per_m_tokens']:.3f}/M")
    print(f"algorithm vs player: {abs(sv['time_s']):.0f} s ({abs(sv['time_pct']):.0f}%) "
          f"{'faster' if sv['time_s'] >= 0 else 'slower'}, token cost {abs(sv['cost_pct']):.0f}% "
          f"{'lower' if sv['cost_pct'] >= 0 else 'higher'}")
    assert answered == 9 and results["scenario"] == scenario
    assert abs(m["player"]["total_s"] - results["played_total_s"]) < 2.0
    print("OK")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:8091/ws",
                     sys.argv[2] if len(sys.argv) > 2 else "cities"))

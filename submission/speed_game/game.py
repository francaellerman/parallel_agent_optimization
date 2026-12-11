"""The live game: three agents work in real time, the player answers them one at a time.

The player picks a scenario on the start screen (scenarios.py): the city game or the app game.

Same rules as sim.py, played out on the clock:
  * all agents start their first turn at the base speed. A turn is pretend
    research (thoughts and fake tool calls) and then a short message with a question;
    thoughts, tool calls and the message are written at the turn's speed, tool waits
    take their fixed time (agents.py);
  * the message arrives in the player's queue when the turn is done;
  * the player always answers the oldest waiting message. With each reply they pick
    a speed tier for that agent's next message;
  * the time a reply took is measured from when that message reached the front of
    the queue with the player free (max(arrival, previous reply)) to when it's sent.
When all agents are done, sim.py searches every combination of speeds for the game's
blocks for the best one (with hindsight, on the player's own answer times), and the
comparison is published. The search takes a few seconds, so it runs in a thread.

`time_scale` > 1 runs the game clock faster than real time (for automated tests).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from .agents import build_turn
from .scenarios import DEFAULT, SCENARIOS, public
from .sim import Message, compare, compare_same_time

TIERS = SCENARIOS[DEFAULT]["tiers"]     # the city game's speed choices (each scenario has its own)


class Game:
    def __init__(self, base_speed: float | None, publish: Callable[[dict], None], time_scale: float = 1.0,
                 scenario: str = DEFAULT):
        """base_speed: tok/s of the 1x tier for every scenario; None uses each scenario's own."""
        self.base_override, self.publish, self.time_scale = base_speed, publish, time_scale
        self.scenario = SCENARIOS[scenario]
        self.reset()

    @property
    def base_speed(self) -> float:
        if self.scenario["absolute"]:                # speeds are fixed GPU setups, not multiples
            return self.scenario["base_speed"]
        return self.base_override or self.scenario["base_speed"]

    @property
    def tiers(self) -> list[float]:
        return self.scenario["tiers"]

    @property
    def specs(self) -> list[dict]:
        return self.scenario["agents"]

    def set_scenario(self, scenario: str) -> None:
        if self.t0 is not None:
            raise ValueError("Reset the game before switching")
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown game {scenario!r}")
        self.scenario = SCENARIOS[scenario]
        self.reset()

    def reset(self) -> None:
        for h in getattr(self, "_timers", []):
            h.cancel()
        self._timers: list[asyncio.TimerHandle] = []
        self.game_id = getattr(self, "game_id", 0) + 1     # a search finishing after a reset is ignored
        self.t0: float | None = None
        self.agents = {a["id"]: {"id": a["id"], "name": a["name"], "turns": len(a["turns"]), "status": "idle",
                                 "output": None, "last_reply": None} for a in self.specs}
        self.queue: list[dict] = []          # {agent, idx, text, tokens, arrive}
        self.current: dict | None = None     # the message the player is answering, plus "start"
        self.last_send = 0.0
        self.messages: list[Message] = []
        self.replies: list[dict] = []        # {start, end} of each answer, for the page's idle counter
        self.player_speeds: dict[tuple[str, int], float] = {}
        self.chat: list[dict] = []           # what the page shows: {agent, role, text, idx, speed?}
        self.results: dict | None = None

    # ------------------------------------------------------------------ clock
    def now(self) -> float:
        return 0.0 if self.t0 is None else (time.monotonic() - self.t0) * self.time_scale

    def _at(self, game_t: float, fn: Callable[[], None]) -> None:
        delay = max(0.0, (game_t - self.now()) / self.time_scale)
        self._timers.append(asyncio.get_running_loop().call_later(delay, fn))

    # ------------------------------------------------------------------ state for the page
    def snapshot(self) -> dict:
        return {"type": "snapshot", "now": self.now(), "started": self.t0 is not None,
                "time_scale": self.time_scale, "base_speed": self.base_speed, "tiers": self.tiers,
                "agents": list(self.agents.values()), "queue": self.queue, "current": self.current,
                "chat": self.chat, "replies": self.replies, "results": self.results,
                "scenario": public(self.scenario), "scenarios": [public(s) for s in SCENARIOS.values()]}

    def _emit(self, kind: str, **fields) -> None:
        self.publish({"type": kind, "now": self.now(), **fields})

    # ------------------------------------------------------------------ game flow
    def start(self) -> None:
        if self.t0 is not None:
            return
        self.t0 = time.monotonic()
        for a in self.specs:
            self._start_output(a["id"], 0, self.base_speed, 0.0)

    def _start_output(self, agent: str, idx: int, speed: float, t: float) -> None:
        spec = next(a for a in self.specs if a["id"] == agent)
        turn = build_turn(spec, idx, self.agents[agent]["last_reply"])
        cursor = t
        for p in turn["pieces"]:                 # when each piece is written / each tool wait ends
            p["start"] = cursor
            cursor += p["tokens"] / speed + p["fixed_s"]
            p["end"] = cursor
        out = {"idx": idx, **turn, "speed": speed, "start": t, "end": cursor}
        self.agents[agent].update(status="writing", output=out)
        self._emit("output_start", agent=agent, output=out)
        self._at(out["end"], lambda: self._arrive(agent, out))

    def _arrive(self, agent: str, out: dict) -> None:
        msg = {"agent": agent, "idx": out["idx"], "message": out["message"], "question": out["question"],
               "final": out["final"], "tokens": out["tokens"], "fixed_s": out["fixed_s"], "arrive": out["end"]}
        self.queue.append(msg)
        self.agents[agent]["status"] = "waiting"
        self.chat.append({"agent": agent, "role": "agent", "idx": out["idx"],
                          "text": f'{out["message"]} {out["question"]}', "tokens": out["tokens"], "speed": out["speed"]})
        self._emit("arrived", agent=agent, idx=out["idx"], queue=self.queue)
        self._next()

    def _next(self) -> None:
        if self.current is None and self.queue:
            msg = self.queue.pop(0)
            self.current = {**msg, "start": max(msg["arrive"], self.last_send)}
            self._emit("current", current=self.current, queue=self.queue)

    def reply(self, agent: str, idx: int, text: str, tier: float) -> None:
        cur = self.current
        if cur is None or cur["agent"] != agent or cur["idx"] != idx:
            raise ValueError("That isn't the message you're answering now")
        last = idx + 1 >= self.agents[agent]["turns"]
        if not last and not any(abs(tier - t) < 1e-9 for t in self.tiers):
            raise ValueError(f"Speed must be one of {self.tiers}")
        tier = next((t for t in self.tiers if abs(tier - t) < 1e-9), tier)
        t = self.now()
        self.messages.append(Message(agent, idx, cur["tokens"], t - cur["start"], cur["fixed_s"]))
        self.replies.append({"start": cur["start"], "end": t})
        self.current, self.last_send = None, t
        self.agents[agent]["last_reply"] = text
        self.chat.append({"agent": agent, "role": "human", "idx": idx, "text": text})
        k = len(self.queue)
        if not last:
            speed = tier * self.base_speed
            self.player_speeds[(agent, idx + 1)] = speed
            self._emit("replied", agent=agent, idx=idx, text=text, human_s=t - cur["start"], k_after=k)
            self._start_output(agent, idx + 1, speed, t)
        else:
            self.agents[agent].update(status="done", output=None)
            self._emit("replied", agent=agent, idx=idx, text=text, human_s=t - cur["start"], k_after=k)
            self._emit("agent_done", agent=agent)
        self._next()
        if all(a["status"] == "done" for a in self.agents.values()):
            self._finish()

    def _finish(self) -> None:
        played, game_id = self.now(), self.game_id
        self._emit("searching")
        sc, args = self.scenario, (list(self.messages), self.base_speed, dict(self.player_speeds), self.tiers)
        if sc["goal"] == "same_time":
            job = lambda: compare_same_time(*args, sc["curve"])
        else:
            job = lambda: compare(*args, sc["w"], sc["curve"])
        fut = asyncio.get_running_loop().run_in_executor(None, job)

        def done(f: asyncio.Future) -> None:
            if f.cancelled() or game_id != self.game_id:          # reset while searching
                return
            res = f.result()
            res["agents"] = [{"id": a["id"], "name": a["name"]} for a in self.specs]
            res["scenario"] = sc["id"]
            res["tier_info"] = public(sc)["tiers"]
            res["played_total_s"] = played
            self.results = res
            self._emit("results", results=res)
        fut.add_done_callback(done)

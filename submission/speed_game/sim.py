"""Event-driven replay of a game, and the search for the best speed for every block.

The world:
  * every agent works through its turns ("blocks") one after another; block i takes
    tokens_i / speed + fixed_i seconds (fixed_i: its tool calls, which take as long at
    any model speed);
  * a finished block's question joins the human's queue; the human answers the oldest
    one, taking the time the player actually took on that question (`human_s`);
  * the answer starts that agent's next block. All agents start at time 0.

Replaying the player's own speeds reproduces their game exactly (tested), so other
speed choices can be compared under the same human.

The optimiser tries every combination of speed tiers for every block (4 tiers, 9 blocks:
262,144 replays) and keeps the one with the lowest

    J = cost / cost(all 1x) + w * time / time(all 1x)

cost = sum over blocks of tokens x price multiple (a pricing.PriceCurve); time = until the last
answer is sent. In dollars, a game's tokens cost a fraction of a cent while any value of
human time is dollars per hour, so time would swamp everything; both are compared
relative to running everything at 1x instead. w = how many % of token cost one % of total
time is worth; DEFAULT_W = 1 weighs them equally: 10% longer is worth 10% of the bill.
It knows in hindsight how long the human took on each question, so it is the best any
speed policy could have done in this game: an upper bound, not something a live policy
could match.
"""

from __future__ import annotations

import heapq
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

from .pricing import LITHOS, PriceCurve

DEFAULT_W = 1.0
SWEEP_W = [0.0, 0.05, 0.2, 0.5, 1.0, 3.0]


@dataclass
class Message:
    agent: str
    idx: int
    tokens: int
    human_s: float                     # time the human took to answer it
    fixed_s: float = 0.0               # tool time in the block, independent of speed


@dataclass
class Run:
    policy: str
    base_speed: float
    curve: PriceCurve = LITHOS
    outputs: list[dict] = field(default_factory=list)   # agent, idx, start, end, speed, tokens, fixed_s
    reviews: list[dict] = field(default_factory=list)   # agent, idx, arrive, start, end, k_after
    queue: list[tuple[float, int]] = field(default_factory=list)   # (time, questions waiting) steps

    def metrics(self) -> dict:
        end = max(r["end"] for r in self.reviews)
        busy = sum(r["end"] - r["start"] for r in self.reviews)
        toks = sum(o["tokens"] for o in self.outputs)
        units = sum(o["tokens"] * self.curve.multiple(o["speed"] / self.base_speed) for o in self.outputs)
        return {
            "policy": self.policy,
            "total_s": end,                                        # until the last answer is sent
            "human_idle_s": end - busy,                            # human with nothing to answer
            "agent_wait_s": sum(r["start"] - r["arrive"] for r in self.reviews),   # questions queued
            "tokens": toks,
            "cost_units": units,                                   # tokens x price multiple
            "dollars_per_m_tokens": self.curve.base_price_per_m * units / toks,
            "mean_speed": sum(o["speed"] for o in self.outputs) / len(self.outputs),
        }


def _blocks(messages: list[Message]) -> tuple[list[str], dict[str, list[Message]]]:
    by_agent: dict[str, list[Message]] = {}
    for m in sorted(messages, key=lambda m: (m.agent, m.idx)):
        by_agent.setdefault(m.agent, []).append(m)
    return list(dict.fromkeys(m.agent for m in messages)), by_agent


def simulate(messages: list[Message], speeds: dict[tuple[str, int], float], base_speed: float,
             policy: str = "fixed", curve: PriceCurve = LITHOS) -> Run:
    """Replay with a speed for every block (agent, idx), recording everything for the page."""
    order, by_agent = _blocks(messages)
    run = Run(policy, base_speed, curve)
    events: list[tuple[float, int, int, str, int]] = []           # (time, kind, tiebreak, agent, idx)

    def start_output(agent: str, idx: int, t: float) -> None:
        sp, msg = speeds[(agent, idx)], by_agent[agent][idx]
        end = t + msg.tokens / sp + msg.fixed_s
        run.outputs.append({"agent": agent, "idx": idx, "start": t, "end": end, "speed": sp,
                            "tokens": msg.tokens, "fixed_s": msg.fixed_s})
        heapq.heappush(events, (end, 0, order.index(agent), agent, idx))   # kind 0: question arrives

    for a in order:
        start_output(a, 0, 0.0)
    queue: list[tuple[str, int, float]] = []
    human_free_at, reviewing = 0.0, None
    run.queue.append((0.0, 0))
    while events or queue or reviewing:
        if reviewing is None and queue:                           # human takes the oldest question
            agent, idx, arrive = queue.pop(0)
            start = max(human_free_at, arrive)
            reviewing = (agent, idx, arrive, start)
            heapq.heappush(events, (start + by_agent[agent][idx].human_s, 1, 0, agent, idx))  # kind 1: answer
            continue
        t, kind, _, agent, idx = heapq.heappop(events)
        if kind == 0:
            queue.append((agent, idx, t))
        else:
            a, i, arrive, start = reviewing
            reviewing, human_free_at = None, t
            run.reviews.append({"agent": a, "idx": i, "arrive": arrive, "start": start, "end": t, "k_after": len(queue)})
            if i + 1 < len(by_agent[a]):
                start_output(a, i + 1, t)
        run.queue.append((t, len(queue) + (1 if reviewing else 0)))
    return run


def _total_time(tok, fix, hum, sp, n_turns) -> float:
    """Fast version of simulate() returning only the total time (sp[a][i]: speed of block i of agent a)."""
    arr = [(tok[a][0] / sp[a][0] + fix[a][0], a, 0) for a in range(len(tok))]
    heapq.heapify(arr)
    free = 0.0
    while arr:                                     # oldest question first; ties by agent order, as in simulate()
        t, a, i = heapq.heappop(arr)
        free = (t if t > free else free) + hum[a][i]
        if i + 1 < n_turns[a]:
            heapq.heappush(arr, (free + tok[a][i + 1] / sp[a][i + 1] + fix[a][i + 1], a, i + 1))
    return free


def search(messages: list[Message], base_speed: float, tiers: list[float],
           curve: PriceCurve = LITHOS) -> list[dict]:
    """Every combination of tiers for every block: [{speeds (tier per block), time, cost_units}]."""
    order, by_agent = _blocks(messages)
    tok = [[m.tokens for m in by_agent[a]] for a in order]
    fix = [[m.fixed_s for m in by_agent[a]] for a in order]
    hum = [[m.human_s for m in by_agent[a]] for a in order]
    n_turns = [len(x) for x in tok]
    keys = [(a, i) for a in order for i in range(len(by_agent[a]))]
    pm = {t: curve.multiple(t) for t in tiers}
    flat_tok = [tok[ai][i] for ai, a in enumerate(order) for i in range(n_turns[ai])]
    out = []
    for combo in itertools.product(tiers, repeat=len(keys)):
        sp, k = [], 0
        for n in n_turns:
            sp.append([c * base_speed for c in combo[k:k + n]])
            k += n
        out.append({"tiers": combo, "time": _total_time(tok, fix, hum, sp, n_turns),
                    "cost_units": sum(t * pm[c] for t, c in zip(flat_tok, combo))})
    return [{"keys": keys, **o} for o in out]


def best(results: list[dict], ref_time: float, ref_cost: float, w: float) -> dict:
    """The combination minimising cost/ref_cost + w * time/ref_time (ties: faster, then cheaper)."""
    return min(results, key=lambda r: (r["cost_units"] / ref_cost + w * r["time"] / ref_time, r["time"], r["cost_units"]))


def compare(messages: list[Message], base_speed: float, player_speeds: dict[tuple[str, int], float],
            tiers: list[float], w: float = DEFAULT_W, curve: PriceCurve = LITHOS) -> dict:
    """Your choices vs. the best speeds (hindsight search) vs. everything at 1x, on your own answer times."""
    order, by_agent = _blocks(messages)
    all_1x = {(a, i): base_speed for a in order for i in range(len(by_agent[a]))}
    ref = simulate(messages, all_1x, base_speed, "all_1x", curve).metrics()
    found = search(messages, base_speed, tiers, curve)
    pick = best(found, ref["total_s"], ref["cost_units"], w)
    opt_speeds = {k: t * base_speed for k, t in zip(pick["keys"], pick["tiers"])}
    runs = {"player": simulate(messages, {**all_1x, **player_speeds}, base_speed, "player", curve),
            "optimal": simulate(messages, opt_speeds, base_speed, "optimal", curve),
            "all_1x": simulate(messages, all_1x, base_speed, "all_1x", curve)}
    sweep = []
    for sw in SWEEP_W:
        b = best(found, ref["total_s"], ref["cost_units"], sw)
        sweep.append({"w": sw, "total_s": b["time"], "cost_units": b["cost_units"],
                      "tiers": {f"{a}/{i}": t for (a, i), t in zip(b["keys"], b["tiers"])}})
    out = {"base_speed": base_speed, "w": w, "combinations": len(found), "sweep": sweep, "price": curve.to_dict(),
           "blocks": len(all_1x),
           "metrics": {k: r.metrics() for k, r in runs.items()},
           "runs": {k: {"outputs": r.outputs, "reviews": r.reviews, "queue": r.queue} for k, r in runs.items()}}
    p, o = out["metrics"]["player"], out["metrics"]["optimal"]
    out["savings_vs_player"] = {
        "time_s": p["total_s"] - o["total_s"], "time_pct": 100 * (p["total_s"] - o["total_s"]) / p["total_s"],
        "human_idle_s": p["human_idle_s"] - o["human_idle_s"],
        "cost_pct": 100 * (p["cost_units"] - o["cost_units"]) / p["cost_units"]}
    return out


# ---------------------------------------------------------------- goal: same finish time, lowest cost
def _constrained_chunk(args):
    """Cheapest combination (with this prefix) finishing within each time limit."""
    tok, fix, hum, n, base_speed, tiers, prices, prefix, limits = args
    flat = [t for row in tok for t in row]
    best = {k: None for k in limits}
    for rest in itertools.product(range(len(tiers)), repeat=len(flat) - len(prefix)):
        combo = prefix + rest
        sp, k = [], 0
        for c in n:
            sp.append([tiers[x] * base_speed for x in combo[k:k + c]])
            k += c
        t = _total_time(tok, fix, hum, sp, n)
        cost = sum(a * prices[x] for a, x in zip(flat, combo))
        for name, lim in limits.items():
            b = best[name]
            if t <= lim + 1e-6 and (b is None or (cost, t) < (b[0], b[1])):
                best[name] = (cost, t, combo)
    return best


def cheapest_within(messages: list[Message], base_speed: float, tiers: list[float], curve,
                    limits: dict[str, float], workers: int | None = None) -> dict[str, dict]:
    """For each named time limit: the cheapest speed for every block that finishes no later (exhaustive)."""
    order, by_agent = _blocks(messages)
    tok = [[m.tokens for m in by_agent[a]] for a in order]
    fix = [[m.fixed_s for m in by_agent[a]] for a in order]
    hum = [[m.human_s for m in by_agent[a]] for a in order]
    n = [len(x) for x in tok]
    keys = [(a, i) for a in order for i in range(len(by_agent[a]))]
    prices = [curve.multiple(t) for t in tiers]
    depth = min(2, len(keys))
    jobs = [(tok, fix, hum, n, base_speed, tiers, prices, pre, limits)
            for pre in itertools.product(range(len(tiers)), repeat=depth)]
    with ProcessPoolExecutor(max_workers=workers or min(8, os.cpu_count() or 1)) as ex:
        parts = list(ex.map(_constrained_chunk, jobs))
    out = {}
    for name in limits:
        found = [p[name] for p in parts if p[name] is not None]
        cost, t, combo = min(found, key=lambda b: (b[0], b[1]))
        out[name] = {"cost_units": cost, "time": t, "speeds": {k: tiers[x] * base_speed for k, x in zip(keys, combo)}}
    return out


def compare_same_time(messages: list[Message], base_speed: float, player_speeds: dict[tuple[str, int], float],
                      tiers: list[float], curve, workers: int | None = None) -> dict:
    """Your choices vs. the cheapest speeds that finish no later than everything at 1x (hindsight search).

    Also, for every single speed s: the cheapest mix finishing no later than everything at s, and the
    cheapest mix finishing no later than you did.
    """
    order, by_agent = _blocks(messages)
    keys = [(a, i) for a in order for i in range(len(by_agent[a]))]
    uniform = {t: simulate(messages, {k: t * base_speed for k in keys}, base_speed, f"all_{t}", curve) for t in tiers}
    player = simulate(messages, {**{k: base_speed for k in keys}, **player_speeds}, base_speed, "player", curve)
    limits = {f"u{i}": uniform[t].metrics()["total_s"] for i, t in enumerate(tiers)}
    limits["player"] = player.metrics()["total_s"]
    found = cheapest_within(messages, base_speed, tiers, curve, limits, workers)
    i1 = tiers.index(1.0)
    runs = {"player": player,
            "optimal": simulate(messages, found[f"u{i1}"]["speeds"], base_speed, "optimal", curve),
            "all_1x": uniform[1.0]}
    frontier = []
    for i, t in enumerate(tiers):
        u = uniform[t].metrics()
        frontier.append({"tier": t, "total_s": u["total_s"], "cost_units": u["cost_units"],
                         "best_cost_units": found[f"u{i}"]["cost_units"], "best_total_s": found[f"u{i}"]["time"]})
    out = {"goal": "same_time", "base_speed": base_speed, "combinations": len(tiers) ** len(keys),
           "price": curve.to_dict(), "blocks": len(keys), "frontier": frontier,
           "same_as_you": {"cost_units": found["player"]["cost_units"], "total_s": found["player"]["time"]},
           "metrics": {k: r.metrics() for k, r in runs.items()},
           "runs": {k: {"outputs": r.outputs, "reviews": r.reviews, "queue": r.queue} for k, r in runs.items()}}
    m = out["metrics"]
    out["savings_vs_1x"] = {"cost_pct": 100 * (1 - m["optimal"]["cost_units"] / m["all_1x"]["cost_units"]),
                            "time_s": m["all_1x"]["total_s"] - m["optimal"]["total_s"]}
    p, o = m["player"], m["optimal"]
    out["savings_vs_player"] = {
        "time_s": p["total_s"] - o["total_s"], "time_pct": 100 * (p["total_s"] - o["total_s"]) / p["total_s"],
        "human_idle_s": p["human_idle_s"] - o["human_idle_s"],
        "cost_pct": 100 * (p["cost_units"] - o["cost_units"]) / p["cost_units"]}
    return out

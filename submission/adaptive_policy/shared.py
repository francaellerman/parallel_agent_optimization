"""Earlier shared-service policy, kept for reproducing the budget experiments.

Admit ready work unless the forecast gives a consistent reason to delay it."""

from dataclasses import asdict, dataclass, field, replace
import hashlib
import itertools
import json
import math
import random
import statistics
import time

from .models import Metadata, ServiceModel, positive
from .shared_engine import Engine, Job, Prices


@dataclass(frozen=True)
class RequestState:
    id: str
    phase: str
    metadata: Metadata
    ready_at: float
    submitted_at: float | None = None
    started_at: float | None = None
    first_token_at: float | None = None
    last_token_at: float | None = None
    generated_tokens: int = 0
    recent_tps: float | None = None
    backend: str = "shared"
    prefill_remaining: float | None = None
    cache_tokens: dict = field(default_factory=dict)

    @property
    def outstanding(self):
        return self.phase in ("submitted", "queued", "prefill", "decode")

    def timing(self, now):
        return {"ready_age_s": now - self.ready_at,
                "outstanding_age_s": None if self.submitted_at is None else now - self.submitted_at,
                "execution_age_s": None if self.started_at is None else now - self.started_at,
                "stream_age_s": None if self.first_token_at is None else now - self.first_token_at,
                "since_last_token_s": None if self.last_token_at is None else now - self.last_token_at}


@dataclass(frozen=True)
class ServerState:
    observed_at: float
    total_running: int | None
    total_waiting: int | None
    our_running: int | None
    our_waiting: int | None
    capacity: int = 4
    kv_usage: float | None = None
    arrival_rate: float = 0.0
    available: bool = True
    max_age_s: float = 2.0

    def __post_init__(self):
        positive(self.observed_at, "observed_at", allow_zero=True)
        positive(self.arrival_rate, "arrival_rate", allow_zero=True)
        positive(self.max_age_s, "max_age_s")
        if not 1 <= self.capacity <= 4:
            raise ValueError("server capacity must be in 1..4")
        for total, ours in ((self.total_running, self.our_running), (self.total_waiting, self.our_waiting)):
            if any(n is not None and (type(n) is not int or n < 0) for n in (total, ours)):
                raise ValueError("request counts must be nonnegative integers or unknown")
            if total is not None and ours is not None and ours > total:
                raise ValueError("our count cannot exceed the total")
        if self.kv_usage is not None and not 0 <= self.kv_usage <= 1:
            raise ValueError("KV usage must be in 0..1")
        if self.total_running is not None and self.total_running > self.capacity:
            raise ValueError("running requests exceed server capacity")

    def view(self, now):
        fresh = 0 <= now - self.observed_at <= self.max_age_s
        running = self.total_running if fresh else None
        waiting = self.total_waiting if fresh else None
        ours = self.our_running if fresh else None
        own_queue = self.our_waiting if fresh else None
        external = None if running is None or ours is None or ours > running else running - ours
        external_queue = None if waiting is None or own_queue is None or own_queue > waiting else waiting - own_queue
        state = "unknown"
        if running is not None and self.available:
            state = "idle" if running == 0 else "busy"
        return {"state": state, "our_running": ours, "external_running": external,
                "total_running": running, "our_waiting": own_queue, "external_waiting": external_queue,
                "total_waiting": waiting, "free_sequence_slots": None if running is None else max(0, self.capacity - running),
                "kv_usage": self.kv_usage if fresh else None, "telemetry_age_s": now - self.observed_at}


@dataclass(frozen=True)
class SharedState:
    now: float
    requests: tuple[RequestState, ...]
    shared: ServerState
    reserved: ServerState
    spent: float = 0.0
    budget: float = 1.0
    leased_at: float | None = None
    reserved_ready_at: float | None = None
    current_cap: int = 4
    revision: int = 0

    def __post_init__(self):
        positive(self.now, "now", allow_zero=True)
        positive(self.spent, "spent", allow_zero=True)
        positive(self.budget, "budget", allow_zero=True)
        if not 1 <= len(self.requests) <= 4 or not 1 <= self.current_cap <= 4:
            raise ValueError("expected one to four agents and a cap in 1..4")
        if len({r.id for r in self.requests}) != len(self.requests):
            raise ValueError("request identities must be distinct")
        for r in self.requests:
            if r.phase not in ("ready", "submitted", "queued", "prefill", "decode", "human", "tool", "done"):
                raise ValueError("unknown request phase")
            stamps = [x for x in (r.ready_at, r.submitted_at, r.started_at, r.first_token_at, r.last_token_at) if x is not None]
            if any(not math.isfinite(t) or t < 0 or t > self.now + 1e-7 for t in stamps) or stamps != sorted(stamps):
                raise ValueError(f"{r.id}: timestamps must be ordered and no later than {self.now}: {stamps}")
            if r.outstanding and r.submitted_at is None:
                raise ValueError("outstanding requests need a submission timestamp")
            if not 0 <= r.generated_tokens <= r.metadata.max_output_tokens:
                raise ValueError("invalid observed token progress")
            if r.backend not in ("shared", "reserved"):
                raise ValueError("unknown backend")
            if r.recent_tps is not None:
                positive(r.recent_tps, "recent_tps")
            if r.prefill_remaining is not None:
                positive(r.prefill_remaining, "prefill_remaining", allow_zero=True)
        if self.leased_at is not None:
            if not 0 <= self.leased_at <= self.now or self.reserved_ready_at is None or self.reserved_ready_at < self.leased_at:
                raise ValueError("invalid lease timestamps")
        elif self.reserved_ready_at is not None:
            raise ValueError("worker readiness requires a lease")

    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["requests"] = tuple(RequestState(**{**r, "metadata": Metadata(**r["metadata"])}) for r in data["requests"])
        for name in ("shared", "reserved"):
            data[name] = ServerState(**data[name])
        return cls(**data)

    def demand(self):
        return {"ready": sum(r.phase == "ready" for r in self.requests),
                "outstanding": sum(r.outstanding for r in self.requests),
                "executing": sum(r.phase in ("prefill", "decode") for r in self.requests),
                "server_queued": sum(r.phase == "queued" for r in self.requests),
                "execution_unknown": sum(r.phase == "submitted" for r in self.requests)}


@dataclass(frozen=True)
class SharedDecision:
    fingerprint: str
    cap: int
    backend: str
    admit: tuple[str, ...]
    queue: tuple[str, ...]
    release_reserved: bool
    expected_s: float | None
    expected_cost: float
    objective: float | None
    budget_blocked: bool
    demand: dict
    shared_gpu: dict
    reserved_gpu: dict
    candidates: int
    budget: dict = field(default_factory=dict)
    selection: dict = field(default_factory=dict)


class SharedScheduler:
    version = "conservative_v1"

    def __init__(self, population, service=None, prices=None, *, seconds_per_dollar=None, workload=None,
                 samples=4, seed=0, watchdog_s=0.5, background_input=500, background_output=180,
                 min_gain_s=.05, min_gain_fraction=.05, max_wait_s=30., planning_budget_s=.05):
        self.population = population
        self.service = service or ServiceModel()
        self.prices = prices or Prices()
        if seconds_per_dollar is not None:
            positive(seconds_per_dollar, "seconds_per_dollar", allow_zero=True)
        if not 1 <= samples <= 64:
            raise ValueError("samples must be in 1..64")
        positive(watchdog_s, "watchdog_s")
        positive(min_gain_s, "min_gain_s", allow_zero=True)
        positive(min_gain_fraction, "min_gain_fraction", allow_zero=True)
        positive(max_wait_s, "max_wait_s")
        positive(planning_budget_s, "planning_budget_s")
        self.weight, self.samples, self.seed = seconds_per_dollar, max(3, samples), seed
        self.min_gain_s, self.min_gain_fraction, self.max_wait_s = min_gain_s, min_gain_fraction, max_wait_s
        self.controller_s = 0.
        self.planning_budget_s = planning_budget_s
        self.workload = workload
        self.watchdog_s = watchdog_s
        self.background_input, self.background_output = background_input, background_output
        self._reserve_key = self._reserve = None

    def rng(self, state, sample, key):
        value = f"{self.seed}:{state.revision}:{sample}:{key}".encode()
        return random.Random(int.from_bytes(hashlib.sha256(value).digest()[:8], "big"))

    def remaining(self, request, state, sample):
        model = self.population.output
        total = self.estimate(model, request.metadata.output_features(), state, sample,
                              request.id, request.generated_tokens)
        return max(1e-6, min(request.metadata.max_output_tokens, total) - request.generated_tokens)

    def wait(self, request, state, sample):
        model = self.population.window if request.phase == "human" else self.population.tool
        if model is None:
            return 0.0
        features = request.metadata.review_features() if request.phase == "human" else (1, 0, 0)
        elapsed = state.now - request.ready_at
        return max(0, self.estimate(model, features, state, sample, request.id + ":wait", elapsed) - elapsed)

    def estimate(self, model, features, state, sample, key, elapsed=0.):
        if sample >= 3:
            return model.sample(features, self.rng(state, sample, key), elapsed)
        # Paired middle/short/long cases, including opposing timings across agents.
        flip = hashlib.sha256(key.encode()).digest()[0] % 2
        quantile = .5 if sample == 0 else (.2 if (sample + flip) % 2 else .8)
        mu, sigma = model.predict(features)
        lower = (math.log(elapsed) - mu) / sigma if elapsed > 0 else -12.
        target = model._log_survival(lower) + math.log1p(-quantile)
        upper = max(12., lower + 12.)
        for _ in range(40):
            middle = (lower + upper) / 2
            if model._log_survival(middle) > target:
                lower = middle
            else:
                upper = middle
        return max(elapsed, math.exp(min(50, mu + sigma * (lower + upper) / 2)))

    def bound(self, state, backend, admitted):
        jobs = [r for r in state.requests if r.id in admitted or r.outstanding]
        shared = sum(self.prices.tokens(r.metadata.input_tokens if r.id in admitted else 0,
                                      r.metadata.max_output_tokens - r.generated_tokens)
                     for r in jobs if (backend if r.id in admitted else r.backend) == "shared")
        reserved = [r for r in jobs if (backend if r.id in admitted else r.backend) == "reserved"]
        if not reserved:
            return shared
        # Drain declared maximum outputs on dedicated capacity. This reserves
        # parallel execution cost, not the cost of serializing every request.
        engine = Engine(self.service, self.prices)
        engine.now = state.now
        engine.leased_at, engine.ready_at = state.leased_at, state.reserved_ready_at
        initial = engine.cost
        for r in reserved:
            remaining = max(1e-6, r.metadata.max_output_tokens - r.generated_tokens)
            prefill = r.prefill_remaining if r.prefill_remaining is not None else 0 if r.phase == "decode" else r.metadata.input_tokens
            job = Job(r.id, "ours", r.id, "reserved", r.submitted_at or state.now,
                      r.metadata.input_tokens, remaining, prefill, max_output_tokens=r.metadata.max_output_tokens)
            if r.phase in ("prefill", "decode"):
                engine.pools["reserved"].running.append(job)
            else:
                engine.pools["reserved"].cache[r.id] = r.cache_tokens.get("reserved", 0)
                engine.pools["reserved"].queue.append(job)
        engine.open()
        engine.fill()
        while engine.active():
            engine.advance(engine.next_event())
        return shared + engine.cost - initial

    def future_reserve(self, state):
        if not any(r.phase != "done" for r in state.requests):
            return {"known": True, "mean": 0., "p90": 0., "calls_mean": 0.}
        if self.prices.input_per_million == self.prices.output_per_million == 0:
            return {"known": True, "mean": 0., "p90": 0., "calls_mean": None}
        if self.workload is None:
            return {"known": False, "mean": None, "p90": None, "calls_mean": None}
        key = (tuple((r.id, r.phase if r.phase in ("human", "tool", "done") else "current", r.metadata) for r in state.requests),
               tuple(self.population.output.weights), tuple(map(tuple, self.population.output.covariance)),
               self.population.output.noise, self.workload.completed, self.workload.continued, self.workload.input_growth)
        if key == self._reserve_key:
            return self._reserve
        costs, counts = [], []
        for sample in range(32):
            seed = hashlib.sha256(f"{self.seed}:{sample}:{key}".encode()).digest()[:8]
            rng = random.Random(int.from_bytes(seed, "big"))
            cost = calls = 0
            for r in state.requests:
                if r.phase == "done":
                    continue
                number = self.workload.sample_calls(rng) + (r.phase in ("human", "tool"))
                context = r.metadata.input_tokens
                for turn in range(min(number, 100)):
                    output = min(r.metadata.max_output_tokens, self.population.output.sample(r.metadata.output_features(), rng))
                    context = min(32768 - r.metadata.max_output_tokens, context + output + self.workload.input_growth)
                    cost += self.prices.tokens(context, output)
                if number > 100:
                    cost += (number - 100) * self.prices.tokens(32768, r.metadata.max_output_tokens)
                calls += number
            costs.append(cost)
            counts.append(calls)
        self._reserve_key = key
        self._reserve = {"known": True, "mean": statistics.fmean(costs), "p90": sorted(costs)[math.ceil(.9 * len(costs)) - 1],
                         "calls_mean": statistics.fmean(counts)}
        return self._reserve

    def next_turn(self, request, state, sample, output, backend):
        waiting = request.phase in ("human", "tool")
        if not waiting:
            if self.workload is None:
                return None
            chance = (self.workload.continued + 1) / (self.workload.completed + self.workload.continued + 2)
            if self.rng(state, sample, request.id + ":continue").random() >= chance:
                return None
        meta = replace(request.metadata, response_tokens=round(output))
        delay = self.wait(request, state, sample) if waiting else self.estimate(
            self.population.window, meta.review_features(), state, sample, request.id + ":review")
        growth = round(self.workload.input_growth) if self.workload else meta.prompt_tokens
        context = min(32768 - meta.max_output_tokens, meta.input_tokens + round(output) + growth)
        meta = replace(meta, input_tokens=context, turn=meta.turn + 1)
        tokens = min(meta.max_output_tokens, self.estimate(
            self.population.output, meta.output_features(), state, sample, request.id + ":next"))
        return delay, Job(request.id + ":next", "ours", request.id, backend, state.now,
                          context, tokens, context, max_output_tokens=meta.max_output_tokens)

    def tail_time(self, request, state, sample, backend):
        output = request.metadata.response_tokens if request.phase in ("human", "tool") else min(
            request.metadata.max_output_tokens, self.population.output.mean(request.metadata.output_features()))
        turn = self.next_turn(request, state, sample, output, backend)
        if turn is None:
            return 0.
        delay, job = turn
        return delay + job.context / self.service.prefill_tokens_per_s + job.output * self.service.step_seconds([job.context])

    def forecast(self, state, cap, backend, order, sample):
        # Simulate the current requests and at most one following response each.
        engine = Engine(self.service, self.prices, capacity=state.shared.capacity)
        engine.now = state.now
        engine.leased_at, engine.ready_at = state.leased_at, state.reserved_ready_at
        initial_cost = engine.cost
        load = state.shared.view(state.now)
        nr, nq = load["external_running"], load["external_waiting"]
        own_running = sum(r.phase in ("prefill", "decode") and r.backend == "shared" for r in state.requests)
        if nr is None:
            upper = max(0, (load["total_running"] if load["total_running"] is not None else state.shared.capacity) - own_running)
            nr = (upper // 2, 0, upper)[sample % 3]
        if nq is None:
            upper = load["total_waiting"] or 0
            nq = (upper // 2, 0, upper)[sample % 3]
        for i in range(nr + nq):
            job = Job(f"external:{i}", "external", "external", "shared", max(0, state.now - 1),
                      self.background_input, self.background_output, 0 if i < nr else self.background_input)
            if i < nr:
                job.started_at = max(0, state.now - 1)
                engine.pools["shared"].running.append(job)
            else:
                engine.pools["shared"].queue.append(job)
        waiting, scheduled = [], []
        order_index = {key: i for i, key in enumerate(order)}
        requests = {r.id: r for r in state.requests}
        for r in state.requests:
            if r.phase == "done":
                continue
            route = r.backend if r.outstanding else backend
            if r.phase in ("human", "tool"):
                delay, job = self.next_turn(r, state, sample, r.metadata.response_tokens, route)
                scheduled.append((state.now + delay, job))
                engine.pools[route].cache[r.id] = r.cache_tokens.get(route, 0)
                continue
            remaining = self.remaining(r, state, sample)
            prefill = r.prefill_remaining
            if prefill is None:
                prefill = 0 if r.generated_tokens else r.metadata.input_tokens
            job = Job(r.id, "ours", r.id, route, r.submitted_at if r.submitted_at is not None else state.now,
                      r.metadata.input_tokens, r.generated_tokens + remaining, prefill,
                      remaining=remaining, max_output_tokens=r.metadata.max_output_tokens)
            if r.phase in ("prefill", "decode"):
                job.started_at = r.started_at
                if r.recent_tps and r.phase == "decode":
                    count = (state.shared if route == "shared" else state.reserved).total_running or 1
                    nominal = 1 / self.service.step_seconds([r.metadata.input_tokens] * count)
                    job.rate_scale = max(.25, min(4, r.recent_tps / nominal))
                engine.pools[route].running.append(job)
            elif r.outstanding:
                engine.pools[route].queue.append(job)
            else:
                waiting.append(job)
                engine.pools[route].cache[r.id] = r.cache_tokens.get(route, 0)
        for pool in engine.pools.values():
            pool.queue.sort(key=lambda j: j.submitted_at)
        engine.fill()
        finish, future_cost = {}, 0.
        rng = self.rng(state, sample, "background")
        arrival = state.now + rng.expovariate(state.shared.arrival_rate) if state.shared.arrival_rate else math.inf
        arrivals = 0
        for _ in range(128):
            reserved = engine.pools["reserved"]
            if engine.leased_at is not None and not reserved.running and not reserved.queue:
                engine.close()
            while arrival <= engine.now + 1e-8:
                engine.submit(Job(f"future:{arrivals}", "external", "external", "shared", engine.now,
                                  self.background_input, self.background_output, self.background_input))
                arrivals += 1
                arrival += rng.expovariate(state.shared.arrival_rate)
            for t, job in list(scheduled):
                if t <= engine.now + 1e-8:
                    job.submitted_at = t
                    waiting.append(job)
                    scheduled.remove((t, job))
            waiting.sort(key=lambda j: (j.id != j.agent, order_index.get(j.agent, 99), j.submitted_at, j.id))
            while waiting and len(engine.active()) < cap:
                job = waiting.pop(0)
                job.submitted_at = engine.now
                engine.submit(job)
            if not engine.active() and not waiting and not scheduled:
                # Future shared token bills are already in future_reserve.
                return max(finish.values(), default=state.now) - state.now, max(0., engine.cost - initial_cost - future_cost)
            next_time = min(engine.next_event(), min((t for t, _ in scheduled), default=math.inf), arrival)
            if not math.isfinite(next_time) or next_time <= engine.now + 1e-8:
                break
            for job in engine.advance(next_time):
                if job.owner != "ours":
                    continue
                finish[job.agent] = job.finished_at
                if job.id != job.agent:
                    if job.backend == "shared":
                        future_cost += self.prices.tokens(job.context, job.generated)
                    continue
                turn = self.next_turn(requests[job.agent], state, sample, job.output, backend)
                if turn is not None:
                    delay, following = turn
                    scheduled.append((engine.now + delay, following))
        # A truncated forecast cannot justify withholding real work.
        return math.inf, math.inf

    def decide(self, state):
        started = time.perf_counter()
        ready = [r for r in state.requests if r.phase == "ready"]
        outstanding = sum(r.outstanding for r in state.requests)
        oldest = tuple(r.id for r in sorted(ready, key=lambda r: (r.ready_at, r.id)))
        overdue = bool(ready and state.now - min(r.ready_at for r in ready) >= self.max_wait_s)
        future = self.future_reserve(state) if self.weight is None else {"known": True, "p90": 0.}
        committed = self.bound(state, "shared", ())
        load = state.shared.view(state.now)
        clear = (load["total_waiting"] == 0 and load["total_running"] is not None
                 and load["total_running"] + len(ready) <= state.shared.capacity
                 and (load["kv_usage"] is None or load["kv_usage"] < .9))
        basic_only = not ready or clear or load["state"] == "unknown"
        orders = (oldest,)
        if not basic_only and not overdue:
            shortest = tuple(r.id for r in sorted(ready, key=lambda r: (
                self.population.output.mean(r.metadata.output_features()), r.ready_at, r.id)))
            overlap = tuple(r.id for r in sorted(ready, key=lambda r: (-statistics.fmean(
                self.tail_time(r, state, i, "shared") for i in range(3)), r.ready_at, r.id)))
            orders = tuple(dict.fromkeys((oldest, shortest, overlap)))
        baseline_action = ("shared", 4, oldest)
        actions = [baseline_action] if basic_only and state.shared.available else list(dict.fromkeys(
            [baseline_action] + list(itertools.product(("shared", "reserved"), range(1, 5), orders))))
        candidates = []
        timed_out = False
        comparison_valid = True
        deadline = time.perf_counter() + self.planning_budget_s
        for backend, cap, order in actions:
            if not getattr(state, backend).available:
                continue
            admit = order[:max(0, cap - outstanding)]
            while admit and state.spent + self.bound(state, backend, admit) > state.budget + 1e-10:
                admit = admit[:-1]
            if ready and not outstanding and not admit:
                continue
            if overdue and outstanding < 4 and (not admit or admit[0] != oldest[0]):
                continue
            if backend == "reserved" and state.leased_at is None and not admit:
                continue
            if state.spent + self.bound(state, backend, admit) > state.budget + 1e-10:
                continue
            samples = []
            if not basic_only and not timed_out and comparison_valid:
                for i in range(self.samples):
                    if time.perf_counter() >= deadline:
                        timed_out = True
                        break
                    samples.append(self.forecast(state, cap, backend, order, i))
                    if not all(math.isfinite(v) for v in samples[-1]):
                        break
            valid = len(samples) == self.samples and all(math.isfinite(t) and math.isfinite(c) for t, c in samples)
            if (backend, cap, order) == baseline_action and not basic_only:
                comparison_valid = valid
            duration = statistics.fmean(t for t, _ in samples) if valid else None
            cost = statistics.fmean(c for _, c in samples) if valid else self.bound(state, backend, order)
            scores = tuple(t + (self.weight or 0) * c for t, c in samples) if valid else ()
            score = statistics.fmean(scores) if valid else None
            fits = future["known"] and state.spent + cost + (future["p90"] or 0.) <= state.budget + 1e-10
            candidates.append(dict(score=score, cost=cost, duration=duration, backend=backend, cap=cap,
                                   admit=admit, order=order, fits=fits, scores=scores))
        shared = [c for c in candidates if c["backend"] == "shared"]
        baseline = next((c for c in shared if c["cap"] == 4 and c["order"] == oldest), None)
        selection = {"policy_version": self.version, "reason": "full_concurrency", "forecast_samples": self.samples,
                     "lookahead": "current requests and at most one follow-up per agent", "overdue": overdue,
                     "baseline_s": baseline["duration"] if baseline else None, "worst_case_gain_s": None,
                     "min_gain_s": self.min_gain_s, "min_gain_fraction": self.min_gain_fraction,
                     "max_wait_s": self.max_wait_s}
        selection.update(planning_budget_s=self.planning_budget_s, planning_budget_reached=timed_out)
        if basic_only:
            selection["reason"] = "no_ready_work" if not ready else "capacity_available" if clear else "unknown_load"
        elif baseline and not baseline["scores"]:
            selection["reason"] = "planning_limit" if timed_out else "forecast_incomplete"
        feasible = [c for c in candidates if c["fits"]] if self.weight is None else candidates
        if not feasible:
            # A future-cost estimate cannot strand affordable current work.
            feasible = candidates
            best = baseline
            if best is None and feasible:
                best = min(feasible, key=lambda c: (c["cost"], c["backend"] != "shared", -c["cap"], c["order"]))
            selection["reason"] = "budget_fallback" if best else "unavailable_or_budget_blocked"
        else:
            best = baseline if baseline in feasible else min(feasible, key=lambda c: (
                c["backend"] != "shared", c["cost"], -c["cap"], c["order"]))
            if best is not baseline:
                selection["reason"] = "budget_or_availability"

            def improve(reference, options, reason):
                if not reference["scores"]:
                    return reference
                margin = max(self.min_gain_s, self.controller_s, time.perf_counter() - started,
                             self.min_gain_fraction * reference["duration"])
                gains = [(min(a - b for a, b in zip(reference["scores"], c["scores"])), c)
                         for c in options if c["scores"]]
                acceptable = [(gain, c) for gain, c in gains if gain > margin]
                if not acceptable:
                    return reference
                gain, chosen = min(acceptable, key=lambda item: (item[1]["score"], item[1]["cost"], -item[1]["cap"]))
                selection.update(reason=reason, worst_case_gain_s=gain, required_gain_s=margin)
                return chosen

            if not basic_only:
                best = improve(best, [c for c in feasible if c["backend"] == best["backend"]], "stable_schedule_gain")
                if best["backend"] == "shared":
                    best = improve(best, [c for c in feasible if c["backend"] == "reserved"], "stable_paid_routing_gain")
        if best:
            score, cost, duration = best["score"], best["cost"], best["duration"]
            backend, cap, admit, order = best["backend"], best["cap"], best["admit"], best["order"]
        else:
            score = duration = None
            cost = 0.
            backend, cap, admit, order = "shared", 4, (), oldest
        reserved_busy = any(r.outstanding and r.backend == "reserved" for r in state.requests)
        release = state.leased_at is not None and not reserved_busy and not (backend == "reserved" and admit)
        if release and any(r.phase != "done" for r in state.requests):
            age = state.now - state.leased_at
            # Keep already-paid capacity until the next watchdog, at no extra charge.
            if age + self.watchdog_s <= self.prices.minimum_lease_s:
                release = False
        if release and not ready:
            gaps = [min((self.wait(r, state, i) for r in state.requests if r.phase in ("human", "tool")),
                        default=math.inf) for i in range(self.samples)]
            gap = statistics.fmean(gaps)
            age = state.now - state.leased_at
            extra = self.prices.lease(age + gap) - self.prices.lease(age) if math.isfinite(gap) else math.inf
            if self.weight is None:
                keep = extra
                reopen = self.prices.lease(self.prices.startup_s) if state.shared.view(state.now)["external_waiting"] else 0
                reserve = future["p90"] if future["known"] else state.budget
            else:
                keep = self.weight * extra if math.isfinite(extra) else math.inf
                reopen = self.prices.startup_s + self.weight * self.prices.lease(self.prices.startup_s)
                reserve = 0
            if keep < reopen and state.spent + committed + reserve + extra + self.prices.reserved_per_s * self.watchdog_s <= state.budget:
                release = False
        ledger = {"limit": state.budget, "spent": state.spent, "committed": committed,
                  "available": max(0, state.budget - state.spent - committed), "future": future,
                  "projected_total": state.spent + cost + future["p90"] if future["known"] else None,
                  "completion_at_risk": not future["known"] or not any(c["fits"] for c in candidates),
                  "mode": "budget" if self.weight is None else "weighted"}
        self.controller_s = time.perf_counter() - started
        selection["controller_s"] = self.controller_s
        selection["forecast_valid"] = bool(best and best["scores"])
        return SharedDecision(state.fingerprint(), cap, backend, admit, order, release, duration, cost, score,
                              bool(ready and not admit and not outstanding and (state.shared.available or state.reserved.available)), state.demand(),
                              state.shared.view(state.now), state.reserved.view(state.now), len(candidates), ledger, selection)

    @staticmethod
    def validate_decision(state, decision):
        if decision.fingerprint != state.fingerprint():
            raise ValueError("stale decision")
        ready = {r.id for r in state.requests if r.phase == "ready"}
        if not set(decision.admit) <= ready or len(set(decision.admit)) != len(decision.admit):
            raise ValueError("invalid admissions")
        if decision.admit and sum(r.outstanding for r in state.requests) + len(decision.admit) > decision.cap:
            raise ValueError("admissions exceed our cap")

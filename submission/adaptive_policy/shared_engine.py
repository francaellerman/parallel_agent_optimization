"""Simulate shared and reserved inference pools without making model calls."""

from dataclasses import dataclass, field
import math

from .models import ServiceModel, positive


@dataclass(frozen=True)
class Prices:
    input_per_million: float = 0.20
    output_per_million: float = 0.60
    reserved_per_s: float = 0.0005
    minimum_lease_s: float = 10.0
    startup_s: float = 1.0
    startup_fee: float = 0.0
    label: str = "illustrative tariff; not a provider quote"

    def __post_init__(self):
        for name in ("input_per_million", "output_per_million", "reserved_per_s",
                     "minimum_lease_s", "startup_s", "startup_fee"):
            positive(getattr(self, name), name, allow_zero=True)

    def tokens(self, input_tokens, output_tokens):
        return (self.input_per_million * input_tokens + self.output_per_million * output_tokens) / 1e6

    def lease(self, seconds):
        return self.startup_fee + self.reserved_per_s * max(seconds, self.minimum_lease_s)


@dataclass
class Job:
    id: str
    owner: str
    agent: str
    backend: str
    submitted_at: float
    context: int
    output: float
    prefill: float
    remaining: float | None = None
    started_at: float | None = None
    first_token_at: float | None = None
    last_token_at: float | None = None
    last_rate: float | None = None
    finished_at: float | None = None
    max_output_tokens: int = 512
    rate_scale: float = 1.0

    def __post_init__(self):
        if self.remaining is None:
            self.remaining = self.output
        if self.owner not in ("ours", "external") or self.backend not in ("shared", "reserved"):
            raise ValueError("invalid job ownership or backend")
        positive(self.context, "context", allow_zero=True)
        positive(self.output, "output")
        positive(self.rate_scale, "rate_scale")
        if self.output > self.max_output_tokens:
            raise ValueError("output exceeds the request's declared limit")

    @property
    def generated(self):
        return max(0, math.floor(self.output - self.remaining + 1e-8))


@dataclass
class Pool:
    queue: list = field(default_factory=list)
    running: list = field(default_factory=list)
    cache: dict = field(default_factory=dict)


class Engine:
    def __init__(self, service=None, prices=None, *, capacity=4, kv_tokens=32768, cache=True):
        self.service = service or ServiceModel()
        self.prices = prices or Prices()
        if not 1 <= capacity <= 4 or kv_tokens <= 0:
            raise ValueError("invalid pool capacity")
        self.capacity, self.kv_tokens, self.cache_enabled = capacity, kv_tokens, cache
        self.pools = {name: Pool() for name in ("shared", "reserved")}
        self.now = 0.0
        self.leased_at = self.ready_at = None
        self.closed_cost = self.token_cost = 0.0
        self.leases = self.external_arrivals = 0
        self.completed = []

    def active(self, owner="ours"):
        return [j for p in self.pools.values() for j in p.running + p.queue if j.owner == owner]

    @property
    def cost(self):
        rent = self.prices.lease(self.now - self.leased_at) if self.leased_at is not None else 0
        return self.closed_cost + self.token_cost + rent

    def open(self):
        if self.leased_at is None:
            self.leased_at = self.now
            self.ready_at = self.now + self.prices.startup_s
            self.leases += 1

    def close(self):
        pool = self.pools["reserved"]
        if pool.queue or pool.running:
            raise ValueError("cannot release a worker with unfinished requests")
        if self.leased_at is not None:
            self.closed_cost += self.prices.lease(self.now - self.leased_at)
            self.leased_at = self.ready_at = None
            pool.cache.clear()

    def submit(self, job):
        if job.context + job.max_output_tokens > self.kv_tokens:
            raise ValueError("request cannot fit the configured KV capacity")
        if any(j.id == job.id for p in self.pools.values() for j in p.queue + p.running):
            raise ValueError("duplicate request")
        if job.backend == "reserved":
            if job.owner != "ours":
                raise ValueError("external requests cannot use reserved capacity")
            self.open()
        if job.owner == "ours" and job.backend == "shared":
            self.token_cost += self.prices.tokens(job.context, 0)
        self.external_arrivals += job.owner == "external"
        self.pools[job.backend].queue.append(job)
        self.fill()

    def fill(self):
        for name, pool in self.pools.items():
            if name == "reserved" and (self.ready_at is None or self.now < self.ready_at - 1e-8):
                continue
            while pool.queue and len(pool.running) < self.capacity:
                job = pool.queue[0]
                used = sum(j.context + j.max_output_tokens for j in pool.running)
                if used + job.context + job.max_output_tokens > self.kv_tokens:
                    break
                pool.queue.pop(0)
                job.started_at = self.now
                if self.cache_enabled and job.owner == "ours":
                    cached = min(pool.cache.get(job.agent, 0), max(0, job.context - 1)) // 16 * 16
                    job.prefill = max(0, job.prefill - cached)
                pool.running.append(job)

    def next_event(self):
        clocks = []
        if self.ready_at is not None and self.ready_at > self.now + 1e-8:
            clocks.append(self.ready_at)
        for pool in self.pools.values():
            rates = self.service.rates([(j.prefill, j.remaining, j.context) for j in pool.running])
            for job, (pre, out) in zip(pool.running, rates):
                out *= job.rate_scale
                clocks.append(self.now + (job.prefill / pre if pre else job.remaining / out))
        return min(clocks, default=math.inf)

    def advance(self, end):
        if end < self.now - 1e-8 or end > self.next_event() + 1e-7:
            raise ValueError("advance must stop at the next event")
        dt = max(0, end - self.now)
        done = []
        for pool in self.pools.values():
            rates = self.service.rates([(j.prefill, j.remaining, j.context) for j in pool.running])
            for job, (pre, out) in zip(pool.running, rates):
                out *= job.rate_scale
                before = job.generated
                emitted = job.output - job.remaining
                job.prefill = max(0, job.prefill - dt * pre)
                job.remaining = max(0, job.remaining - dt * out)
                if job.owner == "ours" and job.backend == "shared":
                    self.token_cost += self.prices.tokens(0, job.generated - before)
                if out:
                    if job.first_token_at is None and job.generated > before:
                        job.first_token_at = min(end, self.now + max(0, 1 - emitted) / out)
                    if job.generated > before:
                        job.last_token_at = end
                    job.last_rate = out
                if job.prefill <= 1e-8 and job.remaining <= 1e-8:
                    job.finished_at = end
                    done.append(job)
                    if self.cache_enabled and job.owner == "ours":
                        pool.cache[job.agent] = job.context + int(job.output) - 1
            pool.running = [j for j in pool.running if j not in done]
        self.now = end
        self.completed.extend(done)
        self.fill()
        return done

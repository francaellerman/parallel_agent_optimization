"""Earlier single-server policy, kept for reproducing the first experiments.

Compare admission and review choices by simulating a few phase changes. Estimate
work beyond that horizon from the learned models. Future turns reuse current
prompt metadata and assume no cache hits.

The cap limits our outstanding calls. Lowering it lets existing calls finish;
it does not change max_num_batched_tokens or generation settings."""

from dataclasses import asdict, dataclass, replace
import hashlib
import itertools
import json
import math
import random
import statistics

from .models import Beliefs, Metadata, ServiceModel, positive


@dataclass(frozen=True)
class Agent:
    id: str
    phase: str  # ready, running, tool, waiting_review, reviewing, done
    metadata: Metadata
    since_s: float
    generated_tokens: int = 0
    prefill_done: bool = False
    review_active_s: float = 0.0  # accumulated active attention, including before a pause
    dependencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class Snapshot:
    revision: int
    now_s: float
    agents: tuple[Agent, ...]
    current_cap: int = 4

    def __post_init__(self):
        positive(self.now_s, "now_s", allow_zero=True)
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("revision must be a nonnegative integer")
        if type(self.current_cap) is not int or not 1 <= self.current_cap <= 4:
            raise ValueError("current_cap must be in 1..4")
        if not 1 <= len(self.agents) <= 4:
            raise ValueError("this controller supports one to four agents")
        ids = {a.id for a in self.agents}
        if len(ids) != len(self.agents) or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("agent IDs must be distinct nonempty strings")
        if sum(a.phase == "reviewing" for a in self.agents) > 1:
            raise ValueError("only one human review can be active")
        for a in self.agents:
            if a.phase not in ("ready", "running", "tool", "waiting_review", "reviewing", "done"):
                raise ValueError(f"unknown phase {a.phase}")
            positive(a.since_s, "since_s", allow_zero=True)
            positive(a.review_active_s, "review_active_s", allow_zero=True)
            if a.since_s > self.now_s:
                raise ValueError("phase cannot start in the future")
            if type(a.generated_tokens) is not int or not 0 <= a.generated_tokens <= a.metadata.max_output_tokens:
                raise ValueError("invalid observed generated_tokens")
            if type(a.prefill_done) is not bool:
                raise ValueError("prefill_done must be boolean")
            if not set(a.dependencies) <= ids or a.id in a.dependencies:
                raise ValueError("unknown or self dependency")
            if a.phase not in ("ready", "done") and any(
                    other.phase != "done" for other in self.agents if other.id in a.dependencies):
                raise ValueError("active agent has an unfinished dependency")
        def visit(key, ancestors):
            if key in ancestors:
                raise ValueError("dependency cycle")
            for dependency in next(a for a in self.agents if a.id == key).dependencies:
                visit(dependency, ancestors | {key})
        for key in ids:
            visit(key, set())

    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if data.pop("schema_version") != 1:
            raise ValueError("unsupported snapshot schema")
        agents = []
        for row in data.pop("agents"):
            row = dict(row)
            row["metadata"] = Metadata(**row["metadata"])
            row["dependencies"] = tuple(row.get("dependencies", []))
            agents.append(Agent(**row))
        return cls(agents=tuple(agents), **data)

    def to_dict(self):
        return {"schema_version": 1, **asdict(self)}


@dataclass(frozen=True)
class Decision:
    snapshot_fingerprint: str
    concurrency_cap: int
    admit_agents: tuple[str, ...]
    inference_queue_order: tuple[str, ...]
    review_queue_order: tuple[str, ...]
    review_next: str | None
    expected_remaining_s: float
    monte_carlo_se_s: float | None
    candidates_evaluated: int
    best_by_cap_s: dict[int, float]
    forced_by_aging: tuple[str, ...]
    model_note: str = "Uncalibrated planning estimate; not measured LFM/vLLM latency."
    human_timing: str = "active_review"

    def to_dict(self):
        return asdict(self)


@dataclass
class _Job:
    agent: Agent
    phase: str
    since: float
    prefill: float = 0.0
    output: float = 0.0
    duration: float = 0.0
    call_index: int = 0
    review_index: int = 0
    tool_index: int = 0


class Scheduler:
    def __init__(self, beliefs=None, service=None, *, samples=16, horizon_events=8,
                 seed=0, aging_s=180.0, switch_margin_s=0.05, population=None):
        self.beliefs = beliefs if beliefs is not None else Beliefs()
        self.service = service if service is not None else ServiceModel()
        self.population = population
        if population is not None:
            # Reuse this user's profile so completed observations affect the next decision.
            self.beliefs = replace(self.beliefs, output=population.output,
                                  tool=population.tool if population.tool is not None else self.beliefs.tool,
                                  call_outcomes=population.call_outcomes if population.call_outcomes is not None else self.beliefs.call_outcomes)
        if type(samples) is not int or not 1 <= samples <= 256:
            raise ValueError("samples must be in 1..256")
        if type(horizon_events) is not int or not 1 <= horizon_events <= 64:
            raise ValueError("horizon_events must be in 1..64")
        positive(aging_s, "aging_s")
        positive(switch_margin_s, "switch_margin_s", allow_zero=True)
        self.samples, self.horizon_events, self.seed = samples, horizon_events, seed
        self.aging_s, self.switch_margin_s = aging_s, switch_margin_s

    def _rng(self, sample, key, stage, index=0):
        # Use the same random draws when comparing actions.
        value = f"{self.seed}:{sample}:{key}:{stage}:{index}".encode()
        return random.Random(int.from_bytes(hashlib.sha256(value).digest()[:8], "big"))

    def _order(self, agents, now, review=False):
        def priority(a):
            age = now - a.since_s
            if review:
                work = (self.population.window.remaining_mean(a.metadata.review_features(), age)
                        if self.population else self.beliefs.review.mean(a.metadata.review_features()))
            else:
                work = self._call_time(a.metadata)
            return (age < self.aging_s, a.since_s if age >= self.aging_s else
                    work / (1 + age / self.aging_s), a.id)
        return sorted(agents, key=priority)

    def _call_time(self, metadata):
        tokens = min(metadata.max_output_tokens, self.beliefs.output.mean(metadata.output_features()))
        return ((metadata.input_tokens - metadata.cached_tokens) / self.service.prefill_tokens_per_s
                + tokens * self.service.step_seconds([metadata.input_tokens]))

    @staticmethod
    def _ready(agents):
        done = {a.id for a in agents if a.phase == "done"}
        return [a for a in agents if a.phase == "ready" and set(a.dependencies) <= done]

    def decide(self, snapshot):
        ready = self._order(self._ready(snapshot.agents), snapshot.now_s)
        waiting = self._order([a for a in snapshot.agents if a.phase == "waiting_review"], snapshot.now_s, True)
        running = sum(a.phase == "running" for a in snapshot.agents)
        human_busy = any(a.phase == "reviewing" for a in snapshot.agents)
        forced_ready = ready[0].id if ready and snapshot.now_s - ready[0].since_s >= self.aging_s else None
        forced_review = waiting[0].id if waiting and snapshot.now_s - waiting[0].since_s >= self.aging_s else None
        reviews = [None] if human_busy or not waiting else ([forced_review] if forced_review else [a.id for a in waiting])
        if self.population and reviews != [None]:
            # Recorded windows cannot tell us how changing the review order affects the user.
            reviews = [waiting[0].id]
        results = []
        for cap in range(1, 5):
            slots = max(0, cap - running)
            for count in range(min(slots, len(ready)) + 1):
                for subset in itertools.combinations([a.id for a in ready], count):
                    # Human activity and external tools must not leave inference
                    # idle when an independent request is eligible to run.
                    if running == 0 and ready and not subset:
                        continue
                    # An overdue request gets the next available physical slot,
                    # including raising a lower cap. Running work is never evicted.
                    if forced_ready and running < 4 and forced_ready not in subset:
                        continue
                    for review in reviews:
                        scores = [self._forecast(snapshot, cap, subset, review, sample)
                                  for sample in range(self.samples)]
                        mean = statistics.fmean(scores)
                        se = statistics.stdev(scores) / math.sqrt(self.samples) if self.samples > 1 else None
                        results.append((mean, cap, subset, review, se))
        best = min(results, key=lambda r: (round(r[0], 9), r[1], r[2], r[3] or ""))
        same_cap = [r for r in results if r[1] == snapshot.current_cap]
        if same_cap:
            incumbent = min(same_cap, key=lambda r: (round(r[0], 9), r[2], r[3] or ""))
            if incumbent[0] <= best[0] + self.switch_margin_s:
                best = incumbent
        score, cap, admit, review, se = best
        inference_order = admit + tuple(a.id for a in ready if a.id not in admit)
        review_order = ((review,) if review else ()) + tuple(a.id for a in waiting if a.id != review)
        return Decision(snapshot.fingerprint(), cap, admit, inference_order, review_order,
                        review, score, se, len(results),
                        {c: min(r[0] for r in results if r[1] == c) for c in range(1, 5)
                         if any(r[1] == c for r in results)},
                        tuple(i for i in (forced_ready, forced_review if not human_busy else None) if i),
                        ("Fitted SWE-chat workload/window models; task completion and GPU timing remain explicit assumptions."
                         if self.population else "Uncalibrated planning estimate; not measured LFM/vLLM latency."),
                        "response_window" if self.population else "active_review")

    @staticmethod
    def reserve(snapshot, decision, *, begin_review=None):
        """Atomically reserve admissions before dispatch, rejecting stale decisions.

        This pure function returns a new snapshot. The caller must replace its
        state under a lock before dispatching requests. Release a reservation on
        dispatch failure. begin_review is an ACTUAL user focus event, optionally
        overriding review_next; a recommendation alone never starts attention.
        """
        if snapshot.fingerprint() != decision.snapshot_fingerprint:
            raise ValueError("stale decision: replan against the current snapshot")
        ready = {a.id for a in Scheduler._ready(snapshot.agents)}
        admitted = set(decision.admit_agents)
        running = sum(a.phase == "running" for a in snapshot.agents)
        if not 1 <= decision.concurrency_cap <= 4 or len(admitted) != len(decision.admit_agents) or not admitted <= ready:
            raise ValueError("illegal admission")
        if admitted and running + len(admitted) > decision.concurrency_cap:
            raise ValueError("admissions exceed concurrency cap")
        if begin_review is not None and (any(a.phase == "reviewing" for a in snapshot.agents) or
                begin_review not in {a.id for a in snapshot.agents if a.phase == "waiting_review"}):
            raise ValueError("cannot interrupt or duplicate a human review")
        agents = []
        for a in snapshot.agents:
            if a.id in admitted:
                a = replace(a, phase="running", since_s=snapshot.now_s, generated_tokens=0,
                            prefill_done=False, metadata=replace(a.metadata, response_tokens=0))
            if a.id == begin_review:
                # Starting to look at an item does not restart its burden window.
                a = replace(a, phase="reviewing", since_s=(a.since_s if decision.human_timing == "response_window"
                                                          else snapshot.now_s))
            agents.append(a)
        return Snapshot(snapshot.revision + 1, snapshot.now_s, tuple(agents), decision.concurrency_cap)

    def _forecast(self, snapshot, cap, admitted, review, sample):
        jobs = {a.id: _Job(a, a.phase, a.since_s) for a in sorted(snapshot.agents, key=lambda a: a.id)}
        time = snapshot.now_s
        b, service = self.beliefs, self.service
        human_phases = ("reviewing", "waiting_review") if self.population else ("reviewing",)
        # Draw transition probabilities once per hypothetical session, preserving
        # uncertainty in the user's completion rate rather than only its mean.
        q = self._rng(sample, "user", "outcomes").betavariate(*b.review_outcomes)
        rng = self._rng(sample, "server", "outcomes")
        counts = [rng.gammavariate(x, 1) if x else 0.0 for x in b.call_outcomes]
        transitions = [x / sum(counts) for x in counts]

        def start_call(j, initial=False):
            meta = j.agent.metadata
            observed = j.agent.generated_tokens if initial else 0
            output = b.output.sample(meta.output_features(), self._rng(sample, j.agent.id, "output", j.call_index), observed)
            total = max(observed, min(meta.max_output_tokens, math.ceil(output)))
            j.output = max(1e-6, total - observed)
            j.prefill = 0 if initial and (j.agent.prefill_done or observed) else meta.input_tokens - meta.cached_tokens
            j.agent = replace(j.agent, metadata=replace(meta, response_tokens=total))
            j.phase, j.since = "running", time

        def start_review(j, initial=False):
            active = j.agent.review_active_s if initial else 0.0
            total = b.review.sample(j.agent.metadata.review_features(),
                                    self._rng(sample, j.agent.id, "review", j.review_index), active)
            j.duration = max(1e-6, total - active)
            j.phase, j.since = "reviewing", time

        def start_window(j, elapsed=0.0):
            total = self.population.window.sample(j.agent.metadata.review_features(),
                    self._rng(sample, j.agent.id, "review", j.review_index), elapsed)
            j.duration = max(1e-6, total - elapsed)

        def start_tool(j, elapsed=0.0):
            total = b.tool.sample((1.0, 0.0, 0.0), self._rng(sample, j.agent.id, "tool", j.tool_index), elapsed)
            j.duration = max(1e-6, total - elapsed)
            j.phase, j.since = "tool", time

        def ready_again(j, human=False):
            j.phase, j.since = "ready", time
            j.agent = replace(j.agent, review_active_s=0, metadata=replace(j.agent.metadata,
                              turn=j.agent.metadata.turn + int(human), cached_tokens=0, response_tokens=0))

        def fill_queues():
            proxies = [replace(j.agent, phase=j.phase, since_s=j.since) for j in jobs.values()]
            slots = max(0, cap - sum(j.phase == "running" for j in jobs.values()))
            for a in self._order(self._ready(proxies), time)[:slots]:
                start_call(jobs[a.id])
            if not self.population and not any(j.phase == "reviewing" for j in jobs.values()):
                waiting = self._order([a for a in proxies if a.phase == "waiting_review"], time, True)
                if waiting:
                    start_review(jobs[waiting[0].id], initial=True)

        for j in jobs.values():
            if j.phase == "running" or j.agent.id in admitted:
                start_call(j, initial=j.phase == "running")
            elif self.population and j.phase in human_phases:
                start_window(j, snapshot.now_s - j.since)
            elif j.phase == "reviewing" or j.agent.id == review:
                start_review(j, initial=True)
            elif j.phase == "tool":
                start_tool(j, snapshot.now_s - j.agent.since_s)

        for _ in range(self.horizon_events):
            running = [j for j in jobs.values() if j.phase == "running"]
            rates = service.rates([(j.prefill, j.output, j.agent.metadata.input_tokens) for j in running])
            clocks = [j.duration for j in jobs.values() if j.phase in human_phases + ("tool",)]
            for j, (prefill_rate, output_rate) in zip(running, rates):
                clocks.append(j.prefill / prefill_rate if prefill_rate else j.output / output_rate)
            if not clocks:
                if all(j.phase == "done" for j in jobs.values()):
                    return time - snapshot.now_s
                fill_queues()
                continue
            dt = min(clocks)
            time += dt
            for j, (prefill_rate, output_rate) in zip(running, rates):
                j.prefill = max(0.0, j.prefill - dt * prefill_rate)
                j.output = max(0.0, j.output - dt * output_rate)
            for j in jobs.values():
                if j.phase in human_phases + ("tool",):
                    j.duration = max(0.0, j.duration - dt)
            for j in jobs.values():
                if j.phase == "running" and j.prefill <= 1e-8 and j.output <= 1e-8:
                    pick = self._rng(sample, j.agent.id, "transition", j.call_index).random()
                    j.call_index += 1
                    if pick < transitions[0]:
                        j.phase, j.since = "waiting_review", time
                        if self.population:
                            start_window(j)
                    elif pick < transitions[0] + transitions[1]:
                        start_tool(j)
                    else:
                        j.phase = "done"
                elif j.phase in human_phases and j.duration <= 1e-8:
                    done = self._rng(sample, j.agent.id, "completion", j.review_index).random() < q
                    j.review_index += 1
                    if done:
                        j.phase = "done"
                    else:
                        ready_again(j, human=True)
                elif j.phase == "tool" and j.duration <= 1e-8:
                    j.tool_index += 1
                    ready_again(j)
            fill_queues()
        return time - snapshot.now_s + self._tail(jobs, cap)

    def _tail(self, jobs, cap):
        """Mean-work bootstrap: max of human load, GPU load, dependency paths.

        This is a terminal heuristic, not a proof of optimality or a guaranteed
        lower bound. It prevents a short horizon from ignoring unfinished tasks.
        """
        b, s = self.beliefs, self.service
        review, tool, done = [v / sum(b.call_outcomes) for v in b.call_outcomes]
        q = b.review_outcomes[0] / sum(b.review_outcomes)
        exit_probability = done + review * q
        human_load = prefill_load = decode_load = 0.0
        paths = {}
        contexts = []
        for key, j in jobs.items():
            if j.phase == "done":
                paths[key] = 0.0
                continue
            m = j.agent.metadata
            output = min(m.max_output_tokens, b.output.mean(m.output_features()))
            response_meta = replace(m, response_tokens=round(output))
            human_model = self.population.window if self.population else b.review
            human = human_model.mean(response_meta.review_features())
            tool_time = b.tool.mean((1.0, 0.0, 0.0))
            prefill = m.input_tokens / s.prefill_tokens_per_s
            inference = prefill + output * s.step_seconds([m.input_tokens])
            fresh = (inference + review * human + tool * tool_time) / exit_probability
            if j.phase in ("ready", "running"):
                remaining_output = j.output if j.phase == "running" else output
                remaining_prefill = j.prefill if j.phase == "running" else m.input_tokens - m.cached_tokens
                following = (tool + review * (1 - q)) / exit_probability
                own = (remaining_prefill / s.prefill_tokens_per_s + remaining_output * s.step_seconds([m.input_tokens])
                       + review * human + tool * tool_time + following * exit_probability * fresh)
                human_load += review * human
                prefill_load += remaining_prefill / s.prefill_tokens_per_s
                decode_load += remaining_output
            elif j.phase in ("waiting_review", "reviewing"):
                remaining = (j.duration if self.population or j.phase == "reviewing" else
                             b.review.remaining_mean(m.review_features(), j.agent.review_active_s))
                following = (1 - q) / exit_probability
                own = remaining + (1 - q) * fresh
                human_load += remaining
            else:  # external tool wait, already sampled conditional on elapsed
                following = 1 / exit_probability
                own = j.duration + fresh
            human_load += following * review * human
            prefill_load += following * prefill
            decode_load += following * output
            paths[key] = own
            contexts.append(m.input_tokens)
        if not contexts:
            return 0.0
        parallel = min(cap, len(contexts))
        gpu_load = prefill_load + decode_load * s.step_seconds([statistics.fmean(contexts)] * parallel) / parallel
        def path(key):
            return paths[key] + max((path(dep) for dep in jobs[key].agent.dependencies), default=0.0)
        return max(0 if self.population else human_load, gpu_load, max(path(key) for key in jobs))

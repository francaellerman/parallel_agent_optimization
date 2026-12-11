"""Choose request order, admission limits, and optional reserved capacity.

Decisions use current metadata and completed observations."""

from dataclasses import asdict, dataclass, field, replace
import hashlib
import itertools
import json
import math

from .models import Metadata, ServiceModel, positive
from .shared_engine import Prices


@dataclass(frozen=True)
class Request:
    request_id: str
    agent_id: str
    turn_index: int
    status: str
    prompt_tokens: int
    input_tokens: int
    max_output_tokens: int
    ready_at: float
    backend_id: str | None = None
    generated_tokens: int | None = None
    submitted_at: float | None = None
    execution_started_at: float | None = None
    first_token_at: float | None = None
    last_token_at: float | None = None
    progress_observed_at: float | None = None
    cached_tokens_by_backend: dict = field(default_factory=dict)

    @property
    def metadata(self):
        return Metadata(self.prompt_tokens, self.input_tokens, turn=self.turn_index,
                        max_output_tokens=self.max_output_tokens)

    @property
    def outstanding(self):
        return self.status != 'ready'


@dataclass(frozen=True)
class AgentState:
    agent_id: str
    phase: str
    phase_started_at: float
    current_request_id: str | None = None
    completed_turns: int = 0
    last_prompt_tokens: int = 0
    last_response_tokens: int = 0


@dataclass(frozen=True)
class ServiceState:
    backend_id: str
    state: str
    observed_at: float
    sequence_capacity: int = 4
    can_start: bool = False
    exclusive: bool = False
    total_running: int | None = None
    total_queued: int | None = None
    our_running: int | None = None
    our_queued: int | None = None
    kv_cache_usage: float | None = None
    lease_started_at: float | None = None
    paid_until: float | None = None

    def load(self, now, max_age=2.):
        fresh = 0 <= now - self.observed_at <= max_age
        running, queued = (self.total_running, self.total_queued) if fresh else (None, None)
        state = 'unknown'
        if running is not None and self.state == 'ready':
            state = 'idle' if running == 0 else 'busy'
        return {'state': state, 'running': running, 'queued': queued,
                'external_running': None if running is None or self.our_running is None else running - self.our_running,
                'external_queued': None if queued is None or self.our_queued is None else queued - self.our_queued}


@dataclass(frozen=True)
class SessionSnapshot:
    session_id: str
    now: float
    revision: int
    requests: tuple[Request, ...]
    agents: tuple[AgentState, ...]
    services: tuple[ServiceState, ...]
    max_outstanding: dict
    budget: float
    spent: float = 0.
    committed: float = 0.

    def __post_init__(self):
        for name in ('now', 'budget', 'spent', 'committed'):
            positive(getattr(self, name), name, allow_zero=True)
        if not self.session_id or type(self.revision) is not int or self.revision < 0:
            raise ValueError('invalid session identity or revision')
        services = {s.backend_id: s for s in self.services}
        agents = {a.agent_id: a for a in self.agents}
        if len(services) != len(self.services) or set(services) != {'shared', 'reserved'}:
            raise ValueError('expected distinct shared and reserved services')
        if len(agents) != len(self.agents) or not 1 <= len(agents) <= 4:
            raise ValueError('expected one to four distinct agents')
        if set(self.max_outstanding) != set(services):
            raise ValueError('each service needs an admission cap')
        ids = {r.request_id for r in self.requests}
        if len(ids) != len(self.requests) or len({r.agent_id for r in self.requests}) != len(ids):
            raise ValueError('one distinct current request per agent')
        for s in self.services:
            if s.state not in ('unavailable', 'stopped', 'starting', 'ready'):
                raise ValueError('invalid service state')
            if type(s.sequence_capacity) is not int or s.sequence_capacity < 1:
                raise ValueError('service capacity must be positive')
            cap = self.max_outstanding[s.backend_id]
            if type(cap) is not int or not 1 <= cap <= s.sequence_capacity:
                raise ValueError('invalid admission cap')
            if not 0 <= s.observed_at <= self.now:
                raise ValueError('invalid service observation time')
            for total, ours in ((s.total_running, s.our_running), (s.total_queued, s.our_queued)):
                if any(n is not None and (type(n) is not int or n < 0) for n in (total, ours)):
                    raise ValueError('counts must be nonnegative integers or unknown')
                if total is not None and ours is not None and ours > total:
                    raise ValueError('own count exceeds total count')
            if s.total_running is not None and s.total_running > s.sequence_capacity:
                raise ValueError('running count exceeds capacity')
            if s.kv_cache_usage is not None and not 0 <= s.kv_cache_usage <= 1:
                raise ValueError('invalid cache usage')
            if s.lease_started_at is not None and not 0 <= s.lease_started_at <= self.now:
                raise ValueError('invalid lease start')
            if s.paid_until is not None and (not math.isfinite(s.paid_until) or s.paid_until < 0):
                raise ValueError('invalid paid interval')
        for a in self.agents:
            if a.phase not in ('ready', 'request_outstanding', 'waiting_human', 'waiting_tool', 'finished'):
                raise ValueError('invalid agent phase')
            if not 0 <= a.phase_started_at <= self.now:
                raise ValueError('invalid agent phase timestamp')
            if any(type(n) is not int or n < 0 for n in (a.completed_turns, a.last_prompt_tokens, a.last_response_tokens)):
                raise ValueError('invalid agent metadata')
            if a.phase in ('ready', 'request_outstanding') and a.current_request_id not in ids:
                raise ValueError('active agent needs a current request')
            if a.phase not in ('ready', 'request_outstanding') and a.current_request_id is not None:
                raise ValueError('waiting or finished agent cannot have a current request')
        for r in self.requests:
            r.metadata
            if not r.request_id or r.agent_id not in agents or agents[r.agent_id].current_request_id != r.request_id:
                raise ValueError('request/agent identity mismatch')
            if r.status not in ('ready', 'submitted', 'queued', 'prefill', 'generating'):
                raise ValueError('invalid request status')
            if agents[r.agent_id].phase != ('request_outstanding' if r.outstanding else 'ready'):
                raise ValueError('request/agent phase mismatch')
            stamps = [x for x in (r.ready_at, r.submitted_at, r.execution_started_at,
                                  r.first_token_at, r.last_token_at, r.progress_observed_at) if x is not None]
            if stamps != sorted(stamps) or any(not math.isfinite(x) or not 0 <= x <= self.now for x in stamps):
                raise ValueError('request timestamps must be ordered on the session clock')
            if r.outstanding and (r.submitted_at is None or r.backend_id not in services):
                raise ValueError('outstanding request needs backend and submission time')
            if not r.outstanding and (r.backend_id is not None or r.submitted_at is not None):
                raise ValueError('ready request cannot already be submitted')
            if r.generated_tokens is not None and (type(r.generated_tokens) is not int or not 0 <= r.generated_tokens <= r.max_output_tokens):
                raise ValueError('invalid observed token count')
            if r.generated_tokens is not None and r.outstanding and r.progress_observed_at is None:
                raise ValueError('known progress needs an observation timestamp')
            for backend, tokens in r.cached_tokens_by_backend.items():
                if backend not in services or (tokens is not None and (type(tokens) is not int or not 0 <= tokens <= r.input_tokens)):
                    raise ValueError('invalid cache observation')

    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        for key, kind in (('requests', Request), ('agents', AgentState), ('services', ServiceState)):
            data[key] = tuple(kind(**row) for row in data[key])
        return cls(**data)


@dataclass(frozen=True)
class Observation:
    event_id: str
    kind: str
    agent_id: str
    ended_at: float
    metadata: Metadata | None = None
    request_id: str | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    started_at: float | None = None
    backend_id: str | None = None
    first_token_at: float | None = None


@dataclass(frozen=True)
class Submission:
    request_id: str
    backend_id: str


@dataclass(frozen=True)
class RoutingDecision:
    based_on_revision: int
    fingerprint: str
    max_outstanding: dict
    submit: tuple[Submission, ...]
    remaining_queue_order: tuple[str, ...]
    reserved_action: str
    reason: str
    diagnostics: dict


class RoutingPolicy:
    version = 'routing_v3'

    def __init__(self, population, service=None, prices=None, *, workload=None, online=True,
                 min_gain_s=.5, min_gain_fraction=.10, max_wait_s=30., seconds_per_dollar=1000.,
                 background_input=500, background_output=180, watchdog_s=.5, mode='adaptive'):
        if mode not in ('adaptive', 'shared', 'reserved', 'threshold'):
            raise ValueError('invalid routing mode')
        self.mode = mode
        self.population, self.workload, self.online = population, workload, online
        self.service, self.prices = service or ServiceModel(), prices or Prices()
        for name, value in (('min_gain_s', min_gain_s), ('min_gain_fraction', min_gain_fraction),
                            ('seconds_per_dollar', seconds_per_dollar)):
            positive(value, name, allow_zero=True)
        positive(max_wait_s, 'max_wait_s')
        positive(watchdog_s, 'watchdog_s')
        self.min_gain_s, self.min_gain_fraction = min_gain_s, min_gain_fraction
        self.max_wait_s, self.weight, self.watchdog_s = max_wait_s, seconds_per_dollar, watchdog_s
        self.background_input, self.background_output = background_input, background_output
        self.session_id = None
        self.seen, self.reserved_queue = set(), set()

    def observe(self, state, events):
        if self.session_id is not None and self.session_id != state.session_id:
            raise ValueError('use a separate policy/profile for each session')
        self.session_id = state.session_id
        agents = {a.agent_id for a in state.agents}
        for e in events:
            key = state.session_id + ':' + e.event_id
            if key in self.seen:
                continue
            if not e.event_id or e.agent_id not in agents or not 0 <= e.ended_at <= state.now:
                raise ValueError('invalid completed observation')
            if e.kind == 'request_completed':
                if not e.request_id or e.metadata is None or e.backend_id not in ('shared', 'reserved'):
                    raise ValueError('completed request needs identity, metadata and backend')
                if e.finish_reason not in ('stop', 'length') or type(e.output_tokens) is not int or e.output_tokens < 1:
                    raise ValueError('only successful responses train the output model')
                if e.output_tokens > e.metadata.max_output_tokens:
                    raise ValueError('output exceeds its limit')
                if self.online:
                    self.population.observe_output(event_id=key, metadata=e.metadata, output_tokens=e.output_tokens,
                                                   truncated=e.finish_reason == 'length')
            elif e.kind == 'human_window_completed':
                if e.metadata is None or e.started_at is None or not 0 <= e.started_at < e.ended_at:
                    raise ValueError('invalid human window')
                if self.online:
                    self.population.observe_window(event_id=key, metadata=e.metadata,
                                                   window_started_s=e.started_at, prompt_sent_s=e.ended_at)
            elif e.kind in ('task_finished', 'task_continued'):
                if self.online and self.workload is not None:
                    self.workload.observe(e.kind == 'task_finished')
            else:
                raise ValueError('unknown observation kind')
            self.seen.add(key)

    def remaining(self, r, scale=1., maximum=False):
        done = r.generated_tokens or 0
        if maximum:
            return r.max_output_tokens - done
        predicted = self.population.output.remaining_mean(r.metadata.output_features(), done)
        return max(0., min(r.max_output_tokens - done, predicted * scale))

    def order(self, state):
        if self.mode != 'adaptive':
            return sorted((r for r in state.requests if not r.outstanding), key=lambda r: (r.ready_at, r.request_id))

        def key(r):
            age = state.now - r.ready_at
            window = self.after_response(r)
            if age >= self.max_wait_s:
                return (0, r.ready_at, r.request_id)
            return (1, -window, -self.remaining(r), r.request_id)
        return sorted((r for r in state.requests if not r.outstanding), key=key)

    def times(self, state, routes, caps, scale=1., maximum=False):
        """Compare just the current wave; external work uses a calibrated typical size."""
        finishes = {}
        for s in state.services:
            rows = [r for r in state.requests if r.outstanding and r.backend_id == s.backend_id]
            rows += [r for r in self.order(state) if routes.get(r.request_id) == s.backend_id]
            if not rows:
                continue
            load = s.load(state.now)
            ext = load['external_running']
            ext = ext if ext is not None else (load['running'] or 0)
            queued = load['external_queued']
            queued = queued if queued is not None else (load['queued'] or 0)
            if s.exclusive:
                ext = queued = 0
            cap = max(caps[s.backend_id], sum(r.outstanding for r in rows))
            cap = max(1, min(s.sequence_capacity, cap))
            width = min(s.sequence_capacity, max(1, min(cap, len(rows)) + ext))
            context = max([r.input_tokens for r in rows] + [self.background_input if ext else 0])
            step = self.service.step_seconds([context] * width)
            typical = self.background_input / self.service.prefill_tokens_per_s + self.background_output * step
            delay = (queued + ext) // s.sequence_capacity * typical
            start = 0.
            if s.state == 'stopped':
                start = self.prices.startup_s
            elif s.state == 'starting':
                leased_at = state.now if s.lease_started_at is None else s.lease_started_at
                start = max(0., leased_at + self.prices.startup_s - state.now)
            slots = [start] * cap
            for r in rows:
                idx = min(range(cap), key=slots.__getitem__)
                cached = r.cached_tokens_by_backend.get(s.backend_id) or 0
                prefill = max(0, r.input_tokens - cached) / self.service.prefill_tokens_per_s * width
                if r.status == 'generating':
                    prefill = 0.
                rate_step = step
                if not maximum and r.status == 'generating' and r.generated_tokens and r.generated_tokens > 1:
                    if r.first_token_at is not None and r.last_token_at is not None and r.last_token_at > r.first_token_at:
                        observed = (r.last_token_at - r.first_token_at) / (r.generated_tokens - 1)
                        if r.progress_observed_at is not None and state.now - r.progress_observed_at <= 2.:
                            rate_step = max(step, observed)
                wait = 0. if r.status in ('prefill', 'generating') else delay
                finish = max(slots[idx], start + wait) + prefill + self.remaining(r, scale, maximum) * rate_step
                finishes[r.request_id] = finish
                slots[idx] = finish
        return finishes

    def after_response(self, request, scale=1.):
        if self.workload is None:
            return 0.
        probability = (self.workload.continued + 1) / (self.workload.completed + self.workload.continued + 2)
        response = int((request.generated_tokens or 0) + self.remaining(request, scale))
        meta = replace(request.metadata, response_tokens=response)
        return probability * self.population.window.mean(meta.review_features()) * (2 - scale)

    def progress_time(self, state, routes, caps, scale=1.):
        """Longest estimated next interaction cycle, with human windows overlapping."""
        finishes = self.times(state, routes, caps, scale)
        by_agent = {r.agent_id: r for r in state.requests}
        horizon = {}
        for agent in state.agents:
            r = by_agent.get(agent.agent_id)
            if r is not None:
                horizon[agent.agent_id] = finishes.get(r.request_id, 0.) + self.after_response(r, scale)
            elif agent.phase in ('waiting_human', 'waiting_tool'):
                meta = Metadata(agent.last_prompt_tokens, agent.last_prompt_tokens + agent.last_response_tokens,
                                response_tokens=agent.last_response_tokens, turn=agent.completed_turns)
                model = self.population.window if agent.phase == 'waiting_human' else self.population.tool
                features = meta.review_features() if agent.phase == 'waiting_human' else (1, 0, 0)
                elapsed = state.now - agent.phase_started_at
                delay = model.remaining_mean(features, elapsed) * (2 - scale) if model is not None else 0.
                output = min(512, self.population.output.mean(meta.output_features()) * scale)
                next_response = meta.input_tokens / self.service.prefill_tokens_per_s + output * self.service.step_seconds([meta.input_tokens])
                horizon[agent.agent_id] = delay + next_response
            else:
                horizon[agent.agent_id] = 0.
        return max(horizon.values(), default=0.), horizon

    def allowance(self, state):
        if self.prices.input_per_million == self.prices.output_per_million == 0:
            return 0.
        if self.workload is None:
            return None
        calls = (self.workload.continued + 1) / max(1, self.workload.completed)
        values = []
        for a in state.agents:
            if a.phase == 'finished':
                continue
            r = next((r for r in state.requests if r.agent_id == a.agent_id), None)
            context = r.input_tokens if r else a.last_prompt_tokens + a.last_response_tokens
            output = r.max_output_tokens if r else 512
            values.append(self.prices.tokens(context + self.workload.input_growth * (calls + 1), output) * (calls + 1))
        return sum(values)

    def cost(self, state, routes, caps):
        reserved = next(s for s in state.services if s.backend_id == 'reserved')
        tokens = 0.
        for r in state.requests:
            backend = r.backend_id if r.outstanding else routes.get(r.request_id)
            if backend == 'shared':
                tokens += self.prices.tokens(0 if r.outstanding else r.input_tokens,
                                            r.max_output_tokens - (r.generated_tokens or 0))
        worst = self.times(state, routes, caps, maximum=True)
        horizon = max((t for key, t in worst.items() if
                       (routes.get(key) or next(r.backend_id for r in state.requests if r.request_id == key)) == 'reserved'), default=0.)
        rental = 0.
        if horizon:
            if reserved.state == 'stopped':
                rental = self.prices.lease(horizon + self.watchdog_s)
            else:
                # paid_until includes prepaid or already committed minimum rental.
                covered = max(state.now, reserved.paid_until or state.now)
                rental = max(0., state.now + horizon + self.watchdog_s - covered) * self.prices.reserved_per_s
        return state.spent + state.committed + tokens + rental

    def decide(self, state, new_observations=()):
        self.observe(state, new_observations)
        ready = self.order(state)
        services = {s.backend_id: s for s in state.services}
        caps = {name: min(len(state.agents), s.sequence_capacity) for name, s in services.items()}
        reserved = services['reserved']
        self.reserved_queue.intersection_update(r.request_id for r in ready)
        routes = {r.request_id: 'shared' for r in ready if services['shared'].state == 'ready'}
        if reserved.state in ('starting', 'ready'):
            routes.update({key: 'reserved' for key in self.reserved_queue})
        allowance = self.allowance(state)
        base, _ = self.progress_time(state, routes, caps)
        inference_baseline = max(self.times(state, routes, caps).values(), default=0.)
        best = base
        reason = 'full_concurrency' if ready else 'no_ready_work'
        candidates = 1
        known_load = services['shared'].load(state.now)['state'] != 'unknown'
        can_route = reserved.exclusive and (reserved.state == 'ready' or
                    reserved.state == 'stopped' and reserved.can_start)
        # Compare all route subsets (at most 16), then admission caps on the chosen route.
        if ready and can_route and known_load and allowance is not None and self.mode == 'adaptive':
            reference_routes = dict(routes)
            for bits in itertools.product((False, True), repeat=len(ready)):
                trial = {r.request_id: 'reserved' if bit else 'shared' for r, bit in zip(ready, bits)}
                if not any(bits):
                    continue
                money = self.cost(state, trial, caps)
                if money + allowance > state.budget + 1e-10:
                    continue
                gains = []
                for scale in (.7, 1., 1.3):
                    before = self.progress_time(state, reference_routes, caps, scale)[0]
                    after = self.progress_time(state, trial, caps, scale)[0]
                    gains.append(before - after - self.weight * max(0., money - self.cost(state, reference_routes, caps)))
                duration = self.progress_time(state, trial, caps)[0]
                candidates += 1
                if min(gains) >= max(self.min_gain_s, inference_baseline * self.min_gain_fraction) and duration < best:
                    routes, best = trial, duration
                    reason = 'reserved_saves_time'
        if self.mode in ('reserved', 'threshold') and can_route:
            load = services['shared'].load(state.now)
            if self.mode == 'reserved' or (load['queued'] or 0) >= 4:
                routes = {r.request_id: 'reserved' for r in ready}
                reason = self.mode + '_baseline'
        # Only restrict new admissions if the current-wave estimate improves reliably.
        chosen_caps = dict(caps)
        if self.mode == 'adaptive' and known_load and ready and not any(state.now - r.ready_at >= self.max_wait_s for r in ready):
            for name, s in services.items():
                for cap in range(1, min(len(state.agents), s.sequence_capacity)):
                    trial_caps = {**chosen_caps, name: cap}
                    gains = [self.progress_time(state, routes, chosen_caps, x)[0] -
                             self.progress_time(state, routes, trial_caps, x)[0] for x in (.7, 1., 1.3)]
                    candidates += 1
                    if min(gains) > max(self.min_gain_s, inference_baseline * self.min_gain_fraction):
                        chosen_caps = trial_caps
                        reason = 'reduce_interference'
        caps = chosen_caps
        # Defer optional paid work before refusing affordable shared progress.
        if self.cost(state, routes, caps) > state.budget + 1e-10:
            routes = {r.request_id: 'shared' for r in ready if services['shared'].state == 'ready'}
            reason = 'budget_fallback'
        while routes and self.cost(state, routes, caps) > state.budget + 1e-10:
            routes.pop(next(r.request_id for r in reversed(ready) if r.request_id in routes))
        targets = {key for key, name in routes.items() if name == 'reserved'}
        action = 'none'
        if reserved.state == 'stopped' and targets:
            action = 'start'
            self.reserved_queue = targets
        elif reserved.state in ('starting', 'ready'):
            active = any(r.outstanding and r.backend_id == 'reserved' for r in state.requests)
            prepaid = (reserved.paid_until or 0) >= state.now + self.watchdog_s
            action = 'keep' if active or targets or prepaid else 'release'
        submit = []
        for name, s in services.items():
            slots = max(0, caps[name] - sum(r.outstanding and r.backend_id == name for r in state.requests))
            ordered = ready
            assigned = sum(routes.get(r.request_id) == name for r in ready)
            load = s.load(state.now)
            if not targets and assigned <= slots and not (load['queued'] or load['external_running']):
                ordered = sorted(ready, key=lambda r: (r.ready_at, r.request_id))
            for r in ordered:
                if slots and routes.get(r.request_id) == name and s.state == 'ready':
                    submit.append(Submission(r.request_id, name))
                    slots -= 1
        submitted = {s.request_id for s in submit}
        queue = tuple(r.request_id for r in ready if r.request_id not in submitted)
        blocked = bool(ready and not routes and not any(r.outstanding for r in state.requests))
        best, horizons = self.progress_time(state, routes, caps)
        diagnostics = {'policy_version': self.version, 'predicted_interaction_horizon_s': best,
                       'baseline_interaction_horizon_s': base, 'agent_horizons_s': horizons,
                       'predicted_current_wave_s': max(self.times(state, routes, caps).values(), default=0.), 'spending_envelope': self.cost(state, routes, caps),
                       'future_allowance': allowance, 'budget_blocked': blocked, 'candidates': candidates,
                       'service_load': {name: s.load(state.now) for name, s in services.items()},
                       'reserved_targets': sorted(targets)}
        return RoutingDecision(state.revision, state.fingerprint(), caps, tuple(submit), queue, action, reason, diagnostics)

    @staticmethod
    def validate_decision(state, decision):
        if state.revision != decision.based_on_revision or state.fingerprint() != decision.fingerprint:
            raise ValueError('stale decision; take a new snapshot')
        services = {s.backend_id: s for s in state.services}
        ready = {r.request_id for r in state.requests if not r.outstanding}
        ids = [s.request_id for s in decision.submit]
        if len(set(ids)) != len(ids) or not set(ids) <= ready:
            raise ValueError('submission is duplicated or not ready')
        if set(decision.remaining_queue_order) != ready - set(ids) or len(set(decision.remaining_queue_order)) != len(decision.remaining_queue_order):
            raise ValueError('remaining queue must contain every deferred request once')
        if set(decision.max_outstanding) != set(services):
            raise ValueError('missing service cap')
        for name, s in services.items():
            cap = decision.max_outstanding[name]
            if type(cap) is not int or not 1 <= cap <= s.sequence_capacity:
                raise ValueError('invalid cap')
            selected = sum(row.backend_id == name for row in decision.submit)
            current = sum(r.outstanding and r.backend_id == name for r in state.requests)
            if selected and (s.state != 'ready' or selected + current > cap):
                raise ValueError('service is unavailable or admission exceeds cap')
        if any(row.backend_id not in services for row in decision.submit):
            raise ValueError('unknown target service')
        reserved = services['reserved']
        if decision.reserved_action == 'start' and (reserved.state != 'stopped' or not reserved.can_start):
            raise ValueError('cannot start reserved service')
        if decision.reserved_action == 'release':
            if any(r.outstanding and r.backend_id == 'reserved' for r in state.requests):
                raise ValueError('cannot release service with outstanding work')
            if reserved.state not in ('ready', 'starting') or any(r.backend_id == 'reserved' for r in decision.submit):
                raise ValueError('cannot release unavailable or newly assigned service')
        if (decision.submit or decision.reserved_action == 'start') and decision.diagnostics['spending_envelope'] > state.budget + 1e-10:
            raise ValueError('decision exceeds spending envelope')
        if decision.reserved_action not in ('none', 'start', 'keep', 'release'):
            raise ValueError('unknown lease action')

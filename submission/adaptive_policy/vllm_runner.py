import asyncio
import json
from dataclasses import asdict, replace
from pathlib import Path
import time
import uuid

import httpx
from openai import AsyncOpenAI

from .predictions import ServiceModel
from .user_model import Population
from .costs import Prices
from .policy import AgentState, Observation, Request, RoutingPolicy, ServiceState, SessionSnapshot
from .followups import Workload


ROOT = Path(__file__).resolve().parent
MODEL = 'LiquidAI/LFM3-1.7B'


class Runner:
    def __init__(self, base, capacity=4, max_tokens=512):
        config = json.loads((ROOT / 'timing_config.json').read_text())
        self.profile = Population.load(ROOT / 'trained_models.json')
        self.policy = RoutingPolicy(self.profile, ServiceModel(**config['service']), Prices(0, 0, 0),
                                    workload=Workload(**config['continuation']))

        self.base, self.capacity, self.max_tokens = base.rstrip('/'), capacity, max_tokens
        self.http = httpx.AsyncClient(timeout=30)
        self.api = AsyncOpenAI(base_url=self.base + '/v1', api_key='local',
                               http_client=self.http, max_retries=0, timeout=600)

        self.start = time.monotonic()
        self.session_id = uuid.uuid4().hex
        self.agents = {key: AgentState(key, 'waiting_human', 0.) for key in 'abcd'}
        self.history = {key: [{'role': 'system', 'content': 'You are a helpful assistant.'}] for key in self.agents}
        self.requests, self.messages, self.last_response = {}, {}, {}
        self.tasks, self.observations, self.updates = [], [], []
        self.revision, self.next_decision = 0, 0.
        self.load, self.observed_at = {}, 0.

        self.directory = Path('policy_runs') / self.session_id
        self.directory.mkdir(parents=True)
        self.log = (self.directory / 'events.jsonl').open('w')

    def now(self):
        return time.monotonic() - self.start

    def record(self, kind, **data):
        self.log.write(json.dumps({'session_id': self.session_id, 'time_s': self.now(),
                                   'event': kind, **data}) + '\n')
        self.log.flush()

    async def tokens(self, **body):
        response = await self.http.post(self.base + '/tokenize', json={'model': MODEL, **body})
        response.raise_for_status()
        return response.json()['count']

    async def prompt(self, agent, text, sent_at=None):
        state = self.agents[agent]
        sent_at = self.now() if sent_at is None else sent_at
        messages = self.history[agent] + [{'role': 'user', 'content': text}]
        count = await self.tokens(messages=messages, add_generation_prompt=True,
                                  chat_template_kwargs={'enable_thinking': False})
        prompt_count = await self.tokens(prompt=text, add_special_tokens=False)

        key = f'{agent}:{state.completed_turns}'

        # The human window runs from the last response to this prompt.
        previous = self.last_response.get(agent)
        if previous is not None:
            if sent_at > state.phase_started_at:
                self.observations.append(Observation(key + ':window', 'human_window_completed', agent,
                    sent_at, previous, started_at=state.phase_started_at))
            self.observations.append(Observation(key + ':continue', 'task_continued', agent, sent_at))

        self.requests[key] = Request(key, agent, state.completed_turns, 'ready', prompt_count, count, self.max_tokens, sent_at)
        self.messages[key] = messages
        self.agents[agent] = replace(state, phase='ready', phase_started_at=sent_at, current_request_id=key)

        self.revision += 1
        self.next_decision = 0.
        self.record('prompt', agent=agent, text=text, sent_at=sent_at)
        return key

    def finish(self, agent):
        state, now = self.agents[agent], self.now()
        self.observations.append(Observation(f'{agent}:{state.completed_turns}:done', 'task_finished', agent, now))
        self.agents[agent] = replace(state, phase='finished', phase_started_at=now)
        self.revision += 1
        self.next_decision = 0.
        self.record('task_finished', agent=agent)

    async def generate(self, key):
        r = self.requests[key]
        text, usage, finish = [], None, None
        first = last = None

        try:
            stream = await self.api.chat.completions.create(
                model=MODEL, messages=self.messages[key], max_tokens=r.max_output_tokens,
                temperature=0, stream=True, extra_body={'chat_template_kwargs': {'enable_thinking': False},
                    'stream_options': {'include_usage': True, 'continuous_usage_stats': True}})

            async with stream:
                async for chunk in stream:
                    usage = chunk.usage or usage
                    for choice in chunk.choices:
                        delta = choice.delta
                        text.append(delta.content or '')
                        if delta.content or getattr(delta, 'reasoning', None) or getattr(delta, 'reasoning_content', None):
                            last = self.now()
                            first = last if first is None else first
                        finish = choice.finish_reason or finish

                    self.requests[key] = replace(r, status='generating' if first is not None else r.status,
                        first_token_at=first, last_token_at=last, progress_observed_at=self.now(),
                        generated_tokens=usage.completion_tokens if usage else None)
                    self.revision += 1

            data = {'text': ''.join(text), 'usage': usage.model_dump(), 'finish': finish, 'ended': self.now()}
            kind = 'completed'
        except Exception as exc:
            kind, data = 'error', {'error': str(exc), 'ended': self.now()}

        agent, state = r.agent_id, self.agents[r.agent_id]
        if kind == 'completed':
            output = data['usage']['completion_tokens']
            self.observations.append(Observation(key, 'request_completed', agent, data['ended'], r.metadata(),
                request_id=key, output_tokens=output, finish_reason=finish, backend_id='shared'))
            self.history[agent] = self.messages[key] + [{'role': 'assistant', 'content': data['text']}]
            self.last_response[agent] = replace(r.metadata(), response_tokens=output)
            state = replace(state, completed_turns=state.completed_turns + 1,
                            last_prompt_tokens=r.prompt_tokens, last_response_tokens=output)
        else:
            self.last_response.pop(agent, None)

        self.agents[agent] = replace(state, phase='waiting_human', phase_started_at=data['ended'], current_request_id=None)
        del self.requests[key], self.messages[key]
        self.revision += 1
        self.next_decision = 0.
        self.updates.append({'event': kind, 'agent': agent, **data})
        self.record(kind, request_id=key, agent=agent, **data)

    async def metrics(self):
        self.load = {}
        try:
            response = await self.http.get(self.base + '/metrics', timeout=2)
            response.raise_for_status()
            for line in response.text.splitlines():
                if not line.startswith('vllm:'):
                    continue
                name = line.split('{', 1)[0].split()[0].removeprefix('vllm:')
                if name in ('num_requests_running', 'num_requests_waiting', 'kv_cache_usage_perc'):
                    self.load[name] = self.load.get(name, 0.) + float(line.split()[-1])
            self.observed_at = self.now()
        except (httpx.HTTPError, ValueError) as exc:
            self.load = {}
            self.record('metrics_error', error=str(exc))

    def snapshot(self):
        now = self.now()
        running = self.load.get('num_requests_running')
        queued = self.load.get('num_requests_waiting')
        running = int(running) if running is not None else None
        queued = int(queued) if queued is not None else None

        # Aggregate metrics do not tell us which tenant is executing.
        shared = ServiceState('shared', 'ready', self.observed_at, self.capacity,
            total_running=running, total_queued=queued, our_running=0 if running == 0 else None,
            our_queued=0 if queued == 0 else None, kv_cache_usage=self.load.get('kv_cache_usage_perc'))
        reserved = ServiceState('reserved', 'unavailable', now, self.capacity)

        return SessionSnapshot(self.session_id, now, self.revision, tuple(self.requests.values()),
            tuple(self.agents.values()), (shared, reserved), {'shared': self.capacity, 'reserved': self.capacity}, 0.)

    async def tick(self):
        if self.now() >= self.next_decision:
            await self.metrics()
            state = self.snapshot()
            decision = self.policy.decide(state, self.observations)
            self.observations.clear()
            self.record('decision', state=asdict(state), decision=asdict(decision))

            for row in decision.submit:
                r = self.requests[row.request_id]
                self.requests[r.request_id] = replace(r, status='submitted', backend_id='shared', submitted_at=self.now())
                self.agents[r.agent_id] = replace(self.agents[r.agent_id], phase='request_outstanding')
                self.tasks.append(asyncio.create_task(self.generate(r.request_id)))

            self.revision += 1
            self.next_decision = self.now() + self.policy.watchdog_s
        else:
            self.policy.observe(self.snapshot(), self.observations)
            self.observations.clear()

        updates, self.updates = self.updates, []
        return updates

    async def close(self):
        try:
            await asyncio.gather(*self.tasks)
            self.policy.observe(self.snapshot(), self.observations)
            self.observations.clear()
            self.profile.save(self.directory / 'profile.json')
        finally:
            await self.api.close()
            self.log.close()

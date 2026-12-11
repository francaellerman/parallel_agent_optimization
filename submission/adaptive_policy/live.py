import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import queue
import time
import urllib.error
import urllib.request
import uuid

from .models import Metadata, ServiceModel
from .population import Population
from .prices import Prices
from .routing import AgentState, Observation, Request, RoutingPolicy, ServiceState, SessionSnapshot
from .workload import Workload

ROOT = Path(__file__).resolve().parent


class Client:
    def __init__(self, base, model, api_key=None):
        self.base, self.model = base.rstrip('/'), model
        self.api_key = api_key or os.environ.get('VLLM_API_KEY')

    def request(self, path, body=None, timeout=30):
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = 'Bearer ' + self.api_key
        data = json.dumps(body).encode() if body is not None else None
        try:
            return urllib.request.urlopen(urllib.request.Request(self.base + path, data, headers), timeout=timeout)
        except urllib.error.HTTPError as exc:
            status = exc.code
            exc.close()
            raise OSError(f'{path}: HTTP {status}') from None

    def tokens(self, **body):
        with self.request('/tokenize', {'model': self.model, **body}) as response:
            return json.load(response)['count']

    def load(self):
        with self.request('/metrics', timeout=2) as response:
            lines = response.read().decode().splitlines()
        values = {}
        for line in lines:
            if not line.startswith('vllm:'):
                continue
            name = line.split('{', 1)[0].split()[0].removeprefix('vllm:')
            if name in ('num_requests_running', 'num_requests_waiting', 'kv_cache_usage_perc'):
                value = float(line.split()[-1])
                if math.isfinite(value) and value >= 0:
                    values[name] = values.get(name, 0.) + value
        return values

    def stream(self, request_id, messages, limit, events, now):
        body = {'model': self.model, 'messages': messages, 'max_tokens': limit,
                'temperature': 0, 'stream': True,
                'chat_template_kwargs': {'enable_thinking': False},
                'stream_options': {'include_usage': True, 'continuous_usage_stats': True}}
        text, usage, finish = [], None, None
        first = last = None
        done = False
        try:
            with self.request('/v1/chat/completions', body, timeout=600) as response:
                for raw in response:
                    line = raw.decode().strip()
                    if not line.startswith('data:'):
                        continue
                    payload = line[5:].strip()
                    if payload == '[DONE]':
                        done = True
                        break
                    chunk = json.loads(payload)
                    if chunk.get('error'):
                        raise RuntimeError(str(chunk['error']))
                    usage = chunk.get('usage') or usage
                    for choice in chunk.get('choices', []):
                        delta = choice.get('delta', {})
                        content = delta.get('content') or ''
                        if content or delta.get('reasoning') or delta.get('reasoning_content'):
                            last = now()
                            first = last if first is None else first
                        text.append(content)
                        finish = choice.get('finish_reason') or finish
                    tokens = usage.get('completion_tokens') if usage else None
                    events.put(('progress', request_id, {'first': first, 'last': last,
                                'tokens': tokens, 'observed': now()}))
            tokens = usage.get('completion_tokens') if usage else None
            if not done or finish not in ('stop', 'length') or type(tokens) is not int or not 0 < tokens <= limit:
                raise ValueError('Response ended without valid usage and finish information')
            content = ''.join(text)
            if not content:
                raise ValueError('Response has no text')
            events.put(('completed', request_id, {'text': content, 'usage': usage,
                        'finish': finish, 'ended': now()}))
        except Exception as exc:
            events.put(('error', request_id, {'error': str(exc), 'ended': now()}))


class Runner:
    def __init__(self, client, agents=('a', 'b', 'c', 'd'), *, capacity=4, context_limit=8192,
                 population=ROOT / 'population.json', calibration=ROOT / 'calibration.json',
                 system='You are a helpful assistant.', log=None):
        if not 1 <= len(agents) <= 4 or len(set(agents)) != len(agents) or not 1 <= capacity <= 4:
            raise ValueError('Use one to four distinct agents and a capacity from 1 to 4')
        config = json.loads(Path(calibration).read_text())
        self.profile = Population.load(population)
        self.policy = RoutingPolicy(self.profile, ServiceModel(**config['service']), Prices(0, 0, 0),
                                    workload=Workload(**config['continuation']))
        self.client, self.capacity, self.context_limit = client, capacity, context_limit
        self.start = time.monotonic()
        self.session_id = uuid.uuid4().hex
        self.agents = {key: AgentState(key, 'waiting_human', 0.) for key in agents}
        self.history = {key: [{'role': 'system', 'content': system}] for key in agents}
        self.requests, self.messages, self.last_response = {}, {}, {}
        self.events, self.observations = queue.Queue(), []
        self.pool = ThreadPoolExecutor(max_workers=capacity)
        self.futures = []
        self.revision = 0
        self.next_decision = 0.
        self.load, self.observed_at = {}, 0.
        self.log = Path(log).open('a') if log else None
        self.closed = False

    def now(self):
        return time.monotonic() - self.start

    def record(self, kind, **data):
        if self.log:
            self.log.write(json.dumps({'session_id': self.session_id, 'time_s': self.now(),
                                      'event': kind, **data}) + '\n')
            self.log.flush()

    def prompt(self, agent, text, max_tokens=512, sent_at=None):
        if self.closed:
            raise ValueError('Runner is closed')
        if agent not in self.agents or not text.strip():
            raise ValueError('Provide an agent ID and a nonempty prompt')
        state = self.agents[agent]
        if state.phase != 'waiting_human':
            raise ValueError('Wait for this agent to finish before sending another prompt')
        sent_at = self.now() if sent_at is None else sent_at
        if not state.phase_started_at <= sent_at <= self.now():
            raise ValueError('Prompt timestamp must follow the last response')
        messages = self.history[agent] + [{'role': 'user', 'content': text}]
        count = self.client.tokens(messages=messages, add_generation_prompt=True,
                                   chat_template_kwargs={'enable_thinking': False})
        prompt_count = self.client.tokens(prompt=text, add_special_tokens=False)
        meta = Metadata(prompt_count, count, turn=state.completed_turns, max_output_tokens=max_tokens)
        if count + max_tokens > self.context_limit:
            raise ValueError('Conversation exceeds the context limit; increase it or start a new session')
        key = f'{agent}:{state.completed_turns}'
        previous = self.last_response.get(agent)
        if previous is not None:
            if sent_at > state.phase_started_at:
                self.observations.append(Observation(key + ':window', 'human_window_completed', agent,
                    sent_at, previous, started_at=state.phase_started_at))
            self.observations.append(Observation(key + ':continue', 'task_continued', agent, sent_at))
        self.requests[key] = Request(key, agent, meta.turn, 'ready', prompt_count, count, max_tokens, sent_at)
        self.messages[key] = messages
        self.agents[agent] = replace(state, phase='ready', phase_started_at=sent_at, current_request_id=key)
        self.revision += 1
        self.next_decision = 0.
        self.record('prompt', agent=agent, text=text, sent_at=sent_at)
        return key

    def finish(self, agent):
        state = self.agents[agent]
        if state.phase != 'waiting_human' or agent not in self.last_response:
            raise ValueError('Mark a task done after a response, with no request pending')
        now = self.now()
        self.observations.append(Observation(f'{agent}:{state.completed_turns}:done', 'task_finished', agent, now))
        self.agents[agent] = replace(state, phase='finished', phase_started_at=now)
        self.revision += 1
        self.next_decision = 0.
        self.record('task_finished', agent=agent)

    def snapshot(self):
        now = self.now()
        running = self.load.get('num_requests_running')
        queued = self.load.get('num_requests_waiting')
        running = int(running) if running is not None else None
        queued = int(queued) if queued is not None else None
        if running is not None and running > self.capacity:
            raise ValueError('Server load exceeds --capacity; use the server sequence capacity')
        # Aggregate metrics do not tell us which tenant is executing.
        shared = ServiceState('shared', 'ready', self.observed_at, self.capacity,
                              total_running=running, total_queued=queued,
                              our_running=0 if running == 0 else None,
                              our_queued=0 if queued == 0 else None,
                              kv_cache_usage=self.load.get('kv_cache_usage_perc'))
        reserved = ServiceState('reserved', 'unavailable', now, self.capacity)
        return SessionSnapshot(self.session_id, now, self.revision, tuple(self.requests.values()),
            tuple(self.agents.values()), (shared, reserved), {'shared': self.capacity, 'reserved': self.capacity}, 0.)

    def tick(self, dispatch=True):
        if self.closed:
            raise ValueError('Runner is closed')
        updates = []
        while True:
            try:
                kind, key, data = self.events.get_nowait()
            except queue.Empty:
                break
            r = self.requests[key]
            if kind == 'progress':
                self.requests[key] = replace(r, status='generating' if data['first'] is not None else r.status,
                    first_token_at=data['first'], last_token_at=data['last'], generated_tokens=data['tokens'],
                    progress_observed_at=data['observed'])
                self.revision += 1
                continue
            agent = r.agent_id
            state = self.agents[agent]
            if kind == 'completed':
                output = data['usage']['completion_tokens']
                self.observations.append(Observation(key, 'request_completed', agent, data['ended'], r.metadata,
                    request_id=key, output_tokens=output, finish_reason=data['finish'], backend_id='shared'))
                self.history[agent] = self.messages[key] + [{'role': 'assistant', 'content': data['text']}]
                self.last_response[agent] = replace(r.metadata, response_tokens=output)
                state = replace(state, completed_turns=state.completed_turns + 1,
                                last_prompt_tokens=r.prompt_tokens, last_response_tokens=output)
            else:
                self.last_response.pop(agent, None)
            self.agents[agent] = replace(state, phase='waiting_human', phase_started_at=data['ended'], current_request_id=None)
            del self.requests[key], self.messages[key]
            self.revision += 1
            self.next_decision = 0.
            updates.append({'event': kind, 'agent': agent, **data})
            self.record(kind, request_id=key, agent=agent, **data)
        if dispatch and self.now() >= self.next_decision:
            try:
                self.load = self.client.load()
                self.observed_at = self.now()
            except (OSError, ValueError) as exc:
                self.load = {}
                self.record('metrics_error', error=str(exc))
            state = self.snapshot()
            decision = self.policy.decide(state, self.observations)
            self.observations.clear()
            self.policy.validate_decision(state, decision)
            self.record('decision', state=asdict(state), decision=asdict(decision))
            for row in decision.submit:
                r = self.requests[row.request_id]
                self.requests[row.request_id] = replace(r, status='submitted', backend_id='shared', submitted_at=self.now())
                self.agents[r.agent_id] = replace(self.agents[r.agent_id], phase='request_outstanding')
                future = self.pool.submit(self.client.stream, r.request_id, self.messages[r.request_id],
                                          r.max_output_tokens, self.events, self.now)
                self.futures.append(future)
            self.revision += 1
            self.next_decision = self.now() + self.policy.watchdog_s
        else:
            self.policy.observe(self.snapshot(), self.observations)
            self.observations.clear()
        return updates

    def close(self, profile_path=None):
        if self.closed:
            return
        self.pool.shutdown(wait=True)
        try:
            self.tick(dispatch=False)
            for future in self.futures:
                future.result()
            if profile_path:
                self.profile.save(profile_path)
        finally:
            self.closed = True
            if self.log:
                self.log.close()

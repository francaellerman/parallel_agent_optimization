"""Convert replay and live-run records into the current policy input."""

from .routing import AgentState, Request, ServiceState, SessionSnapshot


def snapshot(state, session_id, prices, caps=None):
    requests, agents, services = [], [], []
    phases = {'human': 'waiting_human', 'tool': 'waiting_tool', 'done': 'finished'}
    for old in state.requests:
        meta = old.metadata
        active = old.outstanding or old.phase == 'ready'
        request_id = f'{old.id}:{meta.turn}' if active else None
        phase = 'request_outstanding' if old.outstanding else 'ready'
        agents.append(AgentState(
            agent_id=old.id, phase=phases.get(old.phase, phase), phase_started_at=old.ready_at,
            current_request_id=request_id,
            completed_turns=meta.turn + (old.phase in ('human', 'tool', 'done')),
            last_prompt_tokens=meta.prompt_tokens, last_response_tokens=meta.response_tokens,
        ))
        if active:
            observed_at = None
            if old.phase == 'decode':
                observed_at = old.last_token_at if old.last_token_at is not None else state.now
            elif old.phase in ('prefill', 'queued'):
                observed_at = state.now
            requests.append(Request(
                request_id=request_id, agent_id=old.id, turn_index=meta.turn,
                status='generating' if old.phase == 'decode' else old.phase,
                prompt_tokens=meta.prompt_tokens, input_tokens=meta.input_tokens,
                max_output_tokens=meta.max_output_tokens, ready_at=old.ready_at,
                backend_id=old.backend if old.outstanding else None,
                generated_tokens=old.generated_tokens if old.phase in ('decode', 'prefill', 'queued') else None,
                submitted_at=old.submitted_at, execution_started_at=old.started_at,
                first_token_at=old.first_token_at, last_token_at=old.last_token_at,
                progress_observed_at=observed_at, cached_tokens_by_backend=old.cache_tokens,
            ))
    for name, old in (('shared', state.shared), ('reserved', state.reserved)):
        status = 'ready' if old.available else 'unavailable'
        lease = paid = None
        if name == 'reserved' and old.available:
            lease = state.leased_at
            status = 'stopped'
            if lease is not None:
                status = 'starting' if state.reserved_ready_at > state.now else 'ready'
            paid = None if lease is None else max(state.now, lease + prices.minimum_lease_s)
        services.append(ServiceState(name, status, old.observed_at, old.capacity,
                                     name == 'reserved' and old.available, name == 'reserved',
                                     old.total_running, old.total_waiting, old.our_running, old.our_waiting,
                                     old.kv_usage, lease, paid))
    return SessionSnapshot(session_id, state.now, state.revision, tuple(requests), tuple(agents), tuple(services),
                           caps or {'shared': state.current_cap, 'reserved': state.current_cap}, state.budget, state.spent)

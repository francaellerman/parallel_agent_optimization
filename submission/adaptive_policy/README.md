# Request scheduling policy

`RoutingPolicy` is the current policy. It orders ready requests, limits how many
of our requests are outstanding on each backend, and can choose reserved
capacity when the estimated time savings justify its cost. Old single-server
and shared-service policies are kept for comparison.

Python 3.10 or newer is enough to run the policy. It has no external dependencies.
From `submission/`:

```bash
python3 -m adaptive_policy --routing --demo-snapshot > snapshot.json
python3 -m adaptive_policy --routing snapshot.json --population /path/to/population.json
python3 -m adaptive_policy --help
```

Use the fitted population JSON from training. The example snapshot is synthetic.
Add `--service service.json`, `--prices prices.json`, and `--workload workload.json`
to use calibrated timings, prices, and follow-up counts. Without these, timing
and price defaults are illustrative, and optional paid acceleration is disabled
without a workload model. `--observations observations.json` supplies completed
events; `--save-profile profile.json` saves the updated estimates.

For live use, keep one policy object per session. Build a `SessionSnapshot` from
request IDs, token counts, timestamps, agent phases, current service load, and
the budget. Pass completed events to `decide`. Validate the returned decision
against the current snapshot before submitting anything. Apply its queue order,
per-backend admission caps, submissions, and reserved-capacity action in the
caller. Check again on request completion, a new prompt, a service-state change,
and at the watchdog interval (0.5 seconds by default).

The policy does not call vLLM itself. An admission cap limits our outstanding
requests; it does not change vLLM's global `max_num_seqs` or
`max_num_batched_tokens`. Missing or stale load information stays unknown.
Human-window estimates include waiting and interruptions, not just review time.
Budget estimates depend on the timing model and do not guarantee task completion.

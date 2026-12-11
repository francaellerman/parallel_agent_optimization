"""Read a snapshot and print a scheduling decision.

Use --routing for the current policy. Keep the RoutingPolicy object alive in a
running application so it remembers completed observations. This command only
makes one decision; it does not start vLLM or send requests.

--population loads fitted SWE-chat estimates. --service loads timing estimates,
--prices supplies costs, and --workload supplies expected continuation counts.
Without a workload model, the policy avoids optional paid acceleration. Human
windows measure elapsed waiting time, not time spent actively reviewing.

The policy controls our request queue and admission limits. Model weights,
sampling settings, and max_num_batched_tokens stay fixed. --shared and the
default single-server mode retain the earlier policies for old experiments.

python -m adaptive_policy --routing --demo-snapshot
python -m adaptive_policy --routing snapshot.json --population population.json

The built-in demo uses example values, not measurements."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from .models import Beliefs, Metadata, ServiceModel
from .scheduler import Agent, Scheduler, Snapshot
from .population import Population
from .shared import RequestState, ServerState, SharedScheduler, SharedState
from .shared_engine import Prices
from .workload import Workload
from .routing import RoutingPolicy, SessionSnapshot, Observation
from .routing_adapter import snapshot as routing_snapshot


def demo():
    return Snapshot(0, 30.0, (
        Agent("a", "ready", Metadata(160, 800), 10.0),
        Agent("b", "ready", Metadata(600, 2400), 20.0),
        Agent("c", "waiting_review", Metadata(120, 700, response_tokens=320), 15.0),
        Agent("d", "running", Metadata(200, 1000), 25.0, generated_tokens=160, prefill_done=True),
    ), current_cap=2)


def shared_demo():
    return SharedState(30, tuple(RequestState(key, "ready", Metadata(60, 200, max_output_tokens=512), 25)
                                 for key in ("a", "b", "c", "d")),
                       ServerState(30, 4, 8, 0, 0), ServerState(30, 0, 0, 0, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h", action="help", help=argparse.SUPPRESS)
    parser.add_argument("snapshot", nargs="?", type=Path, help="JSON state; see --demo-snapshot")
    parser.add_argument("--demo", action="store_true", help="decide for a built-in four-agent snapshot")
    parser.add_argument("--demo-snapshot", action="store_true", help="print the example input JSON")
    parser.add_argument("--profile", type=Path, help="optional saved workflow beliefs; hand-set beliefs alone are experimental")
    parser.add_argument("--population", type=Path, help="fitted SWE-chat population or personalized profile; uses overlapping response windows")
    parser.add_argument("--service", type=Path, help="JSON ServiceModel coefficients; defaults are uncalibrated")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--horizon-events", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--routing", action="store_true", help="use the current routing_v3 request/service interface")
    parser.add_argument("--observations", type=Path, help="JSON list of completed observations for --routing")
    parser.add_argument("--save-profile", type=Path, help="save the updated user model locally")
    parser.add_argument("--shared", action="store_true", help="use the shared-service and priced routing policy")
    parser.add_argument("--prices", type=Path, help="JSON Prices fields; omitted prices are illustrative")
    parser.add_argument("--budget", type=float, help="total session budget in dollars; overrides the snapshot limit")
    parser.add_argument("--workload", type=Path, help="JSON continuation model fitted on completed workflows")
    args = parser.parse_args()
    if sum((args.snapshot is not None, args.demo, args.demo_snapshot)) != 1:
        parser.error("choose a snapshot file, --demo, or --demo-snapshot")
    if args.snapshot and not (args.population or args.profile):
        parser.error("real snapshots require --population or --profile; hand-set defaults are demo-only")
    if (args.shared or args.routing) and not args.demo_snapshot and not args.population:
        parser.error("--shared and --routing require a fitted --population")
    try:
        if args.routing:
            prices = Prices(**json.loads(args.prices.read_text())) if args.prices else Prices()
            snapshot = SessionSnapshot.from_dict(json.loads(args.snapshot.read_text())) if args.snapshot else routing_snapshot(shared_demo(), 'demo', prices)
            if args.budget is not None:
                snapshot = replace(snapshot, budget=args.budget)
            if args.demo_snapshot:
                result = asdict(snapshot)
            else:
                profile = Population.load(args.population)
                service = ServiceModel(**json.loads(args.service.read_text())) if args.service else ServiceModel()
                workload = Workload(**json.loads(args.workload.read_text())) if args.workload else None
                policy = RoutingPolicy(profile, service, prices, workload=workload)
                rows = json.loads(args.observations.read_text()) if args.observations else []
                events = [Observation(**{**r, 'metadata': Metadata(**r['metadata']) if r.get('metadata') else None}) for r in rows]
                decision = policy.decide(snapshot, events)
                policy.validate_decision(snapshot, decision)
                result = asdict(decision)
                if args.save_profile:
                    profile.save(args.save_profile)
        elif args.shared:
            snapshot = SharedState.from_dict(json.loads(args.snapshot.read_text())) if args.snapshot else shared_demo()
            if args.budget is not None:
                snapshot = replace(snapshot, budget=args.budget)
            if args.demo_snapshot:
                result = asdict(snapshot)
            else:
                service = ServiceModel(**json.loads(args.service.read_text())) if args.service else ServiceModel()
                prices = Prices(**json.loads(args.prices.read_text())) if args.prices else Prices()
                workload = Workload(**json.loads(args.workload.read_text())) if args.workload else None
                scheduler = SharedScheduler(Population.load(args.population), service, prices, samples=args.samples,
                                            seed=args.seed, workload=workload)
                result = asdict(scheduler.decide(snapshot))
        elif args.demo_snapshot:
            result = demo().to_dict()
        else:
            snapshot = Snapshot.from_dict(json.loads(args.snapshot.read_text())) if args.snapshot else demo()
            profile = Beliefs.from_dict(json.loads(args.profile.read_text())) if args.profile else Beliefs()
            service = ServiceModel(**json.loads(args.service.read_text())) if args.service else ServiceModel()
            if any(a.metadata.input_tokens + a.metadata.max_output_tokens > 8192 for a in snapshot.agents):
                raise ValueError("snapshot exceeds the planned LFM server's 8192-token context")
            population = Population.load(args.population) if args.population else None
            scheduler = Scheduler(profile, service, samples=args.samples, horizon_events=args.horizon_events, seed=args.seed,
                                  population=population)
            result = scheduler.decide(snapshot).to_dict()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

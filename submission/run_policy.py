import argparse
import asyncio
import json
from pathlib import Path
import queue
import sys
import threading

import httpx

from adaptive_policy.live import Client, ROOT, Runner


async def main():
    ap = argparse.ArgumentParser(description='Run parallel chats through the policy on a vLLM server.')
    ap.add_argument('--h', action='help', help=argparse.SUPPRESS)
    ap.add_argument('--base-url', default='http://127.0.0.1:8000', help='server URL without /v1')
    ap.add_argument('--model', help='served model name; detected if the server has one model')
    ap.add_argument('--agents', nargs='+', default=['a', 'b', 'c', 'd'])
    ap.add_argument('--capacity', type=int, choices=range(1, 5), default=4, help='server max_num_seqs')
    ap.add_argument('--max-tokens', type=int, default=512)
    ap.add_argument('--context-limit', type=int, default=8192)
    ap.add_argument('--population', type=Path, default=ROOT / 'population.json')
    ap.add_argument('--calibration', type=Path, default=ROOT / 'calibration.json')
    ap.add_argument('--system', default='You are a helpful assistant.')
    ap.add_argument('--prompts', type=Path, help='JSON object mapping agent IDs to initial prompts')
    ap.add_argument('--once', action='store_true', help='exit after the initial prompts finish')
    ap.add_argument('--log', type=Path, help='write prompts, responses, timestamps, and decisions as JSONL')
    ap.add_argument('--save-profile', type=Path, help='save updated estimates on exit')
    args = ap.parse_args()
    if args.once and not args.prompts:
        ap.error('--once needs --prompts')
    if args.max_tokens < 1 or args.context_limit <= args.max_tokens:
        ap.error('Context limit must leave room for a prompt and a positive output limit')
    client = Client(args.base_url, args.model)
    if not args.model:
        models = (await client.api.models.list()).data
        if len(models) != 1:
            ap.error('Specify --model when the server lists more than one model')
        client.model = models[0].id
    prompts = json.loads(args.prompts.read_text()) if args.prompts else {}
    if not isinstance(prompts, dict) or not set(prompts) <= set(args.agents):
        ap.error('Initial prompts must map configured agent IDs to text')
    if any(not isinstance(text, str) or not text.strip() for text in prompts.values()):
        ap.error('Each initial prompt must be nonempty text')
    if args.once and not prompts:
        ap.error('--once needs at least one prompt')
    runner = Runner(client, args.agents, capacity=args.capacity, context_limit=args.context_limit,
                    population=args.population, calibration=args.calibration, system=args.system, log=args.log)
    inputs = queue.Queue()

    def read_input():
        for line in sys.stdin:
            inputs.put((line.strip(), runner.now()))
        inputs.put(('/quit', runner.now()))

    failed = False

    def show(updates):
        nonlocal failed
        for row in updates:
            failed = failed or row['event'] == 'error' or row.get('finish') == 'length'
            if row['event'] == 'error':
                print(f"\n{row['agent']} ERROR: {row['error']}\n", flush=True)
            else:
                label = ' (output limit reached)' if row['finish'] == 'length' else ''
                print(f"\n{row['agent']} AGENT{label}\n\n{row['text']}\n", flush=True)

    try:
        for agent, prompt in prompts.items():
            await runner.prompt(agent, prompt, args.max_tokens)
        if not args.once:
            print('Enter: a your prompt\n/done a marks a task finished. /quit drains submitted work and exits.', flush=True)
            threading.Thread(target=read_input, daemon=True).start()
        quitting = args.once
        while True:
            show(await runner.tick())
            if quitting and not runner.requests:
                break
            if not quitting:
                try:
                    line, sent_at = inputs.get_nowait()
                except queue.Empty:
                    line = ''
                if line:
                    command, _, text = line.partition(' ')
                    try:
                        if command == '/quit':
                            quitting = True
                        elif command == '/done':
                            runner.finish(text.strip())
                        else:
                            await runner.prompt(command, text, args.max_tokens, sent_at)
                    except (KeyError, ValueError, OSError, httpx.HTTPError) as exc:
                        print(f'Could not accept prompt: {exc}', flush=True)
            await asyncio.sleep(.02)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print('\nWaiting for submitted requests to finish.', flush=True)
    finally:
        await runner.close(args.save_profile)
    if args.once and failed:
        raise SystemExit(1)


if __name__ == '__main__':
    asyncio.run(main())

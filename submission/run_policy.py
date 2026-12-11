import asyncio
import queue
import sys
import threading

import httpx

from adaptive_policy.live import Client, ROOT, Runner


# Edit these before running the file.
BASE_URL = 'http://127.0.0.1:8000'
MODEL = None  # Detect the served model when None.
AGENTS = ['a', 'b', 'c', 'd']
CAPACITY = 4  # Match the server's max_num_seqs.
MAX_TOKENS = 512
CONTEXT_LIMIT = 8192
SYSTEM = 'You are a helpful assistant.'
POPULATION = ROOT / 'population.json'
CALIBRATION = ROOT / 'calibration.json'
INITIAL_PROMPTS = {}  # For example: {'a': 'Explain...', 'b': 'Compare...'}
INTERACTIVE = True  # False runs INITIAL_PROMPTS and exits.
LOG = None
SAVE_PROFILE = None


async def main():
    client = Client(BASE_URL, MODEL)
    if MODEL is None:
        models = (await client.api.models.list()).data
        if len(models) != 1:
            await client.api.close()
            raise ValueError('Set MODEL to the served model name')
        client.model = models[0].id
    runner = Runner(client, AGENTS, capacity=CAPACITY, context_limit=CONTEXT_LIMIT,
                    population=POPULATION, calibration=CALIBRATION, system=SYSTEM, log=LOG)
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
        for agent, prompt in INITIAL_PROMPTS.items():
            await runner.prompt(agent, prompt, MAX_TOKENS)
        if INTERACTIVE:
            print('Enter: a your prompt\n/done a marks a task finished. /quit drains submitted work and exits.', flush=True)
            threading.Thread(target=read_input, daemon=True).start()
        quitting = not INTERACTIVE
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
                            await runner.prompt(command, text, MAX_TOKENS, sent_at)
                    except (KeyError, ValueError, OSError, httpx.HTTPError) as exc:
                        print(f'Could not accept prompt: {exc}', flush=True)
            await asyncio.sleep(.02)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print('\nWaiting for submitted requests to finish.', flush=True)
    finally:
        await runner.close(SAVE_PROFILE)
    if not INTERACTIVE and failed:
        raise SystemExit(1)


if __name__ == '__main__':
    asyncio.run(main())

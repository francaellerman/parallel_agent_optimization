# speed_game: three agents, one human, and who pays for speed

A browser game, no GPUs. Three agents work for you at once. Each one does pretend
research (thoughts, fake tool calls and their results), then stops to ask you a short
question. You answer one at a time, oldest first. With every answer you pick how fast
that agent works on its next step. Faster costs more per token. Tool calls take the
same time at any speed. Each agent's last turn only asks you to confirm.

The start screen offers two games, 9 answers each:

| Game | Agents (turns) | Speeds and prices | Score |
|---|---|---|---|
| **Choose a city** | San Francisco, New York, Chicago (3 each) | 0.5×, 1×, 1.4×, 1.8× of 6 tok/s; LithosAI price curve | weighted time + cost |
| **Build an app (long outputs)** | Backend (5), Frontend (2), QA & docs (2), ~3,000 tokens per step | five H100 batch sizes, 35–179 tok/s | cheapest at the same finish time |

## The city game (report: "Live simulation game")

When all 9 are answered, the server tries **every** speed combination for the 9 steps
(4^9 = 262,144) by replaying the game with your answer times, and picks the lowest

    J = cost / cost(all 1×)  +  w · time / time(all 1×),   w = 1

Price per token at s × the base speed is m(s) = r / (1 + r − s) times the base price
(the batching curve: a decode step of t0 + k·B seconds), with r = 1.45 fitted to
LithosAI's advertised 1.4× and 1.8× tiers ($0.60/M at 1×).

The report's results table comes from two earlier 4-agent versions of this game
(4^12 combinations, base 4 tok/s): `games/game-20261209-215825.json` and
`games/game-20261209-220625.json`. The game now has three agents. The first heuristic
policy shown in the report ("Always standard" figure) is no longer in the code.

## The app game (report: "Final live simulation game")

The five speeds are setups for a 70B-class model on 8 rented H100s at $3/GPU-hour
(`gpu_cost.py`):

| Speed | Batch | $ per M tokens |
|---|---|---|
| 35 tok/s | 256 | $0.74 |
| 89 tok/s | 64 | $1.17 |
| 144 tok/s | 16 | $2.88 |
| 171 tok/s | 4 | $9.76 |
| 179 tok/s | 1 | $37.26 |

**Best speeds** is the cheapest of all 5^9 = 1.95M combinations that finishes no later
than every step at 144 tok/s (about 12 s on 8 cores). The game behind the report's final
figure is `games/game-20261210-190309.json`.

Both searches are hindsight optima: they know how long you took on every answer.

## Run it (from `submission/`)

```bash
python3 run_game.py                    # creates .venv on first run; then open http://127.0.0.1:8090
```

Options: `--base-speed` (tok/s of 1× in the city game), `--port`, `--log-dir`
(finished games are saved there as JSON, default `speed_game/games/`).

## Files

| File | What it does |
|---|---|
| `scenarios.py` | The two games: agents, price curve, speeds, goal |
| `agents.py` | City game script and `build_turn` (turn format) |
| `app.py` | App game script: coding agents with ~3,000-token `write` steps |
| `gpu_cost.py` | Roofline cost model: per-user speed and $/M token for each H100 batch size |
| `pricing.py` | The LithosAI curve and the H100 tier table |
| `sim.py` | Event-driven replay for given speeds, the brute-force searches, the comparisons |
| `game.py` | The live game on the clock, following the same rules as `sim.py` |
| `server.py` | FastAPI + WebSocket server for the page |
| `static/index.html` | Game chooser, the game, and the results view |
| `games/` | Saved games used in the report |

## Tests

```bash
python -m speed_game.tests.test_sim          # price curve, simulator, search, both live games == replay
python -m speed_game.server --port 8091 --time-scale 20 --log-dir /tmp/sg &
python -m speed_game.tests.play_bot ws://127.0.0.1:8091/ws app      # a bot plays a full game (or: cities)
```

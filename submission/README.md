# Parallel Agent Optimization: source code

Code behind the final report, by report section. To play the game, just run
`python3 run_game.py`: the first run creates `.venv/` here and installs the game's
packages into it. For the other scripts, `pip install -r requirements.txt`.

```
run_game.py                sets up .venv if needed, then starts the game server on localhost
swe_chat/                  2-agent simulations on SWE-chat traces (report: "2-agent Simulations")
  parse_swe_chat.py          SWE-chat Claude Code JSONL -> timed human/agent blocks (processed.json)
  simulate_parallel.py       replays sessions on one clock at chosen agent speeds
  plot_speed_sweep.py        speeds one agent up 0.5x-5x, others fixed -> figures/per_agent_speed_sweep.png
  plot_trace.py              whole-trace timeline image -> figures/trace_timelines/
  visualize_trace.py         live terminal timeline (works for the 3-4-agent trace too)
  test_replay.py             unit tests for the parser and the replay
  find_parallel/             finds users running sessions in parallel from timestamps -> candidates.csv
  traces/parallel_00N/       processed traces (001-004: 2 agents, 005: 3-4 agents) + provenance
  figures/                   the figures used in the report
speed_game/                live simulation game and brute-force search (report: "Live simulation game"
                           and "Final live simulation game"); see speed_game/README.md
```

## Run

```bash
cd swe_chat
python -m unittest test_replay
python plot_speed_sweep.py                              # all traces, default sweep
python plot_trace.py traces/parallel_001/processed.json
python visualize_trace.py                               # 3-4-agent trace in the terminal
cd ..
python3 run_game.py                                     # open http://127.0.0.1:8090
python -m speed_game.tests.test_sim
```

The raw SWE-chat JSONL (input to `parse_swe_chat.py`) and the dataset parquet files
(input to `find_parallel/`) are not included: SWE-chat is gated on Hugging Face.
`find_parallel/active.py` takes `sessions.parquet` and the output of
`extract_conversation_times.py`.

Not in this folder: the BLIS batch-size sweeps and the LFM3-1.7B GPU tests (run
separately), and the 9-agent timeline figure.

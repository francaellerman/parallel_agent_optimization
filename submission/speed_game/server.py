"""Web server for the speed game: one game at a time, shared by every open page.

    python -m speed_game.server [--port 8090] [--base-speed 6] [--time-scale 1]

then open http://127.0.0.1:8090. The page talks over one WebSocket:
  page -> server   {"type": "start", "scenario"?} | {"type": "reply", agent, idx, text, tier} | {"type": "reset"}
  server -> page   snapshot, output_start, arrived, current, replied, agent_done, results, error
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from .game import Game

STATIC = Path(__file__).parent / "static"


def create_app(base_speed: float | None, time_scale: float, log_dir: Path | None) -> FastAPI:
    queues: set[asyncio.Queue] = set()

    def publish(ev: dict) -> None:
        for q in queues:
            q.put_nowait(ev)
        if ev.get("type") == "results" and log_dir is not None:     # keep every finished game
            log_dir.mkdir(parents=True, exist_ok=True)
            path = log_dir / f"game-{time.strftime('%Y%m%d-%H%M%S')}.json"
            path.write_text(json.dumps({"scenario": game.scenario["id"], "base_speed": game.base_speed, "chat": game.chat,
                                        "results": ev["results"]}, indent=1) + "\n")

    game = Game(base_speed, publish, time_scale)
    app = FastAPI()

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        q: asyncio.Queue = asyncio.Queue()
        queues.add(q)
        await socket.send_json(game.snapshot())

        async def pump():
            while True:
                await socket.send_json(await q.get())

        sender = asyncio.create_task(pump())
        try:
            while True:
                msg = await socket.receive_json()
                try:
                    if msg.get("type") == "start":
                        if msg.get("scenario") and msg["scenario"] != game.scenario["id"] and game.t0 is None:
                            game.set_scenario(str(msg["scenario"]))
                            publish(game.snapshot())            # the page learns the new agents first
                        game.start()
                    elif msg.get("type") == "reply":
                        game.reply(msg["agent"], int(msg["idx"]), str(msg.get("text", "")), float(msg["tier"]))
                    elif msg.get("type") == "reset":
                        game.reset()
                        publish(game.snapshot())
                except (ValueError, KeyError) as e:
                    await socket.send_json({"type": "error", "message": str(e)})
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()
            queues.discard(q)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--base-speed", type=float, default=None,
                    help="tokens/s of the 1x tier for every game (default: each game's own, 6 tok/s: with three "
                         "agents and ~18 s answers, about one question waits at a time)")
    ap.add_argument("--time-scale", type=float, default=1.0, help="game seconds per real second (tests)")
    ap.add_argument("--log-dir", default="speed_game/games", help="where finished games are saved")
    a = ap.parse_args()
    print(f"speed game on http://{a.host}:{a.port}/", flush=True)
    uvicorn.run(create_app(a.base_speed, a.time_scale, Path(a.log_dir)), host=a.host, port=a.port,
                log_level="warning")


if __name__ == "__main__":
    main()

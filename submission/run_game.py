#!/usr/bin/env python3
"""Start the speed game server on localhost (default http://127.0.0.1:8090).

    python3 run_game.py                 # from any directory
    python3 run_game.py --port 8091     # same options as speed_game/server.py

The first run creates a virtual environment in submission/.venv and installs the
game's packages into it (needs internet once). Later runs reuse it.
"""

import os
import subprocess
import sys
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
GAME_PACKAGES = ["fastapi==0.165.1", "uvicorn==0.55.0", "websockets==17.4"]   # as in requirements.txt


def in_venv() -> bool:
    return Path(sys.prefix).resolve() == VENV.resolve()


def ensure_venv() -> None:
    """Create .venv and install the game's packages, then re-run this script with its Python."""
    if not VENV_PY.exists():
        print(f"Creating virtual environment in {VENV} ...", flush=True)
        venv.create(VENV, with_pip=True)
    try:
        subprocess.run([str(VENV_PY), "-c", "import fastapi, uvicorn, websockets"],
                       check=True, capture_output=True)
    except subprocess.CalledProcessError:
        print("Installing " + ", ".join(GAME_PACKAGES) + " ...", flush=True)
        subprocess.run([str(VENV_PY), "-m", "pip", "install", "--quiet", *GAME_PACKAGES], check=True)
    os.execv(str(VENV_PY), [str(VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    if not in_venv():
        ensure_venv()                   # does not return
    sys.path.insert(0, str(HERE))
    os.chdir(HERE)                      # so finished games are saved to speed_game/games/
    from speed_game.server import main
    main()

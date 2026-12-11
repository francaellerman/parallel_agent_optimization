"""The games you can pick on the start screen: agents, price curve and pacing for each."""

from __future__ import annotations

from . import agents, app
from .gpu_cost import menu
from .pricing import LITHOS, h100_curve

STANDARD_TIERS = [0.5, 1.0, 1.4, 1.8]     # times the base speed (LithosAI's 1x/1.4x/1.8x + a slow tier)
_H100 = h100_curve(base_batch=16)
_H100_BASE = next(x for x in menu() if x["batch"] == 16)["tok_s"]

SCENARIOS = {
    "cities": {
        "id": "cities", "title": "Choose a city",
        "blurb": "Three agents each research a city to live in (San Francisco, New York, Chicago) and ask you "
                 "about cost, nature, nightlife and food. 3 turns each.",
        "agents": agents.AGENTS, "curve": LITHOS, "base_speed": 6.0, "w": 1.0,
        "tiers": STANDARD_TIERS, "goal": "weighted", "absolute": False,
        "final_yes": ("Keep it", "Yes, keep it on the shortlist."),
        "final_no": ("Drop it", "No, drop it."),
    },
    "app": {
        "id": "app", "title": "Build an app (long outputs)",
        "blurb": "Three coding agents build a habit-tracker app, writing ~3,000 tokens per step. Speeds are "
                 "GPU batch sizes, from cheap and slow to batch 1. Backend has 5 turns; frontend and QA 2 each.",
        "agents": app.AGENTS, "curve": _H100, "base_speed": _H100_BASE, "w": None,
        "tiers": [sp for sp, _ in _H100.points], "goal": "same_time", "absolute": True,
        "batches": [x["batch"] for x in menu()],
        "final_yes": ("Merge it", "Yes, ship it."),
        "final_no": ("Not yet", "Not yet, let me look again."),
    },
}
DEFAULT = "cities"


def tier_info(sc: dict) -> list[dict]:
    """The speed buttons: speed multiple, tok/s, price multiple, and two labels."""
    out, base, curve = [], sc["base_speed"], sc["curve"]
    for i, t in enumerate(sc["tiers"]):
        m = curve.multiple(t)
        if sc["absolute"]:
            label, sub = f"{t * base:.0f} tok/s", f"batch {sc['batches'][i]} · ${m * curve.base_price_per_m:.2f}/M"
        else:
            label, sub = f"{t}×", f"{t * base:.1f} tok/s · price {m:.2f}×"
        out.append({"t": t, "tok_s": t * base, "price": m, "label": label, "sub": sub})
    return out


def public(sc: dict) -> dict:
    """What the page needs to know about a scenario."""
    return {"id": sc["id"], "title": sc["title"], "blurb": sc["blurb"], "base_speed": sc["base_speed"], "w": sc["w"],
            "goal": sc["goal"], "absolute": sc["absolute"], "tiers": tier_info(sc),
            "price": sc["curve"].to_dict(), "final_yes": list(sc["final_yes"]), "final_no": list(sc["final_no"]),
            "agents": [{"id": a["id"], "name": a["name"], "turns": len(a["turns"])} for a in sc["agents"]]}

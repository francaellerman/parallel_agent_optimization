from __future__ import annotations

import math
from dataclasses import dataclass

LITHOS_OFFERS = [(1.4, 1.00 / 0.60), (1.8, 1.40 / 0.60), (1.8, 1.00 / 0.50)]
BASE_PRICE_PER_M = 0.60


def fit_r(offers=LITHOS_OFFERS) -> float:
    def loss(log_r: float) -> float:
        r = math.exp(log_r)
        return sum((math.log(r / (1 + r - s)) - math.log(m)) ** 2 for s, m in offers if 1 + r > s)

    lo, hi = math.log(0.6), math.log(20.0)
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    for _ in range(200):
        if loss(a) < loss(b):
            hi, b = b, a
            a = hi - g * (hi - lo)
        else:
            lo, a = a, b
            b = lo + g * (hi - lo)
    return math.exp((lo + hi) / 2)


R = fit_r()
SPEED_LIMIT = 1 + R


@dataclass(frozen=True)
class PriceCurve:
    name: str
    r: float
    base_price_per_m: float      # $ per M output tokens at 1x
    source: str

    def multiple(self, s: float) -> float:
        if s >= 1 + self.r:
            raise ValueError(f"speed {s:.2f}x is at or above the batch-of-one limit {1 + self.r:.2f}x")
        return self.r / (1 + self.r - s)

    def to_dict(self) -> dict:
        return {"name": self.name, "r": self.r, "base_price_per_m": self.base_price_per_m, "source": self.source}


LITHOS = PriceCurve("LithosAI", R, BASE_PRICE_PER_M,
                    "LithosAI DeepSeek V4.1 Flash, $0.60/M at 1x; r fitted to its 1.4x and 1.8x tiers")


def price_multiple(s: float) -> float:
    return LITHOS.multiple(s)


# ---------------------------------------------------------------- fixed tiers (H100 model)
@dataclass(frozen=True)
class TierCurve:
    name: str
    points: tuple
    base_price_per_m: float
    source: str
    r: float = 0.0

    def multiple(self, s: float) -> float:
        for sp, m in self.points:
            if abs(sp - s) < 1e-6:
                return m
        raise ValueError(f"speed {s:.3f}x is not one of this menu's speeds")

    def to_dict(self) -> dict:
        return {"name": self.name, "r": self.r, "base_price_per_m": self.base_price_per_m, "source": self.source,
                "points": [list(p) for p in self.points]}


def h100_curve(base_batch: int = 16) -> TierCurve:
    from .gpu_cost import menu
    items = menu()
    base = next(x for x in items if x["batch"] == base_batch)
    pts = tuple((x["tok_s"] / base["tok_s"], x["usd_per_m"] / base["usd_per_m"]) for x in items)
    return TierCurve("H100 model (70B, TP8)", pts, base["usd_per_m"],
                     "modelled: 70B-class model on 8 rented H100s at $3/GPU-hour; batch size sets the speed "
                     "(gpu_cost.py)")

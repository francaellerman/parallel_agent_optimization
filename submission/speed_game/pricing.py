"""Price of an agent's output speed.

LITHOS (the city game) is fitted to LithosAI's advertised speed tiers. The app game uses a
fixed tier table from the H100 cost model in gpu_cost.py (h100_curve, below).

LithosAI sells the same models at a base speed and faster tiers for more money:
  DeepSeek V4.1 Flash   Fast  1.4x speed (350+ vs 250+ tok/s) at 1.67x price ($1.00 vs $0.60)
                        Ultra 1.8x speed (450+ vs 250+ tok/s) at 2.33x price ($1.40 vs $0.60)
  GLM-5.3-Flash         Ultra 1.8x speed (450+ vs 250+ tok/s) at 2.00x price ($1.00 vs $0.50)

Between and around those points we use the batching curve:

    m(s) = r / (1 + r - s)        s = speed / base speed, m = price per token / base price

It comes from a server where a decode step takes t0 + k*B for batch size B: per-user
speed is 1/(t0 + k*B) and cost per token (t0 + k*B)/B. Smaller batches are faster
and dearer, without bound as s nears the batch-of-one limit 1 + r; bigger batches
are slower and cheaper, down to r / (1 + r) as s -> 0. r is fitted to the three
offers above by least squares on log price (same as speed_cost.fit_r): r = 1.453,
which puts 1.4x at 1.38x price (advertised 1.67x) and 1.8x at 2.22x (2.33x / 2.00x).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# (speed multiple, price multiple) of each LithosAI offer, relative to its base tier
LITHOS_OFFERS = [(1.4, 1.00 / 0.60), (1.8, 1.40 / 0.60), (1.8, 1.00 / 0.50)]
BASE_PRICE_PER_M = 0.60      # $ per M output tokens, LithosAI DeepSeek V4.1 Flash base tier


def fit_r(offers=LITHOS_OFFERS) -> float:
    """Least squares on log price for m(s) = r / (1 + r - s); golden-section search on log r."""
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
SPEED_LIMIT = 1 + R          # price is infinite at or above this multiple of the base speed


@dataclass(frozen=True)
class PriceCurve:
    """m(s) = r / (1 + r - s): price per token at s x the base speed, relative to the base price."""
    name: str
    r: float
    base_price_per_m: float      # $ per M output tokens at 1x
    source: str                  # one line for the results page

    def multiple(self, s: float) -> float:
        if s >= 1 + self.r:
            raise ValueError(f"speed {s:.2f}x is at or above the batch-of-one limit {1 + self.r:.2f}x")
        return self.r / (1 + self.r - s)

    def to_dict(self) -> dict:
        return {"name": self.name, "r": self.r, "base_price_per_m": self.base_price_per_m, "source": self.source}


LITHOS = PriceCurve("LithosAI", R, BASE_PRICE_PER_M,
                    "LithosAI DeepSeek V4.1 Flash, $0.60/M at 1x; r fitted to its 1.4x and 1.8x tiers")


def price_multiple(s: float) -> float:
    """Price per token at `s` times the base speed on the LithosAI curve, relative to the base price."""
    return LITHOS.multiple(s)


# ---------------------------------------------------------------- fixed tiers (H100 model)
@dataclass(frozen=True)
class TierCurve:
    """Prices for a fixed menu of speeds: (speed multiple, price multiple) pairs, 1x = the base tier."""
    name: str
    points: tuple                # ((speed multiple, price multiple), ...)
    base_price_per_m: float
    source: str
    r: float = 0.0               # unused; kept so the page can treat every curve alike

    def multiple(self, s: float) -> float:
        for sp, m in self.points:
            if abs(sp - s) < 1e-6:
                return m
        raise ValueError(f"speed {s:.3f}x is not one of this menu's speeds")

    def to_dict(self) -> dict:
        return {"name": self.name, "r": self.r, "base_price_per_m": self.base_price_per_m, "source": self.source,
                "points": [list(p) for p in self.points]}


def h100_curve(base_batch: int = 16) -> TierCurve:
    """The gpu_cost menu as a curve, with 1x = the speed and price of `base_batch`."""
    from .gpu_cost import menu
    items = menu()
    base = next(x for x in items if x["batch"] == base_batch)
    pts = tuple((x["tok_s"] / base["tok_s"], x["usd_per_m"] / base["usd_per_m"]) for x in items)
    return TierCurve("H100 model (70B, TP8)", pts, base["usd_per_m"],
                     "modelled: 70B-class model on 8 rented H100s at $3/GPU-hour; batch size sets the speed "
                     "(gpu_cost.py)")

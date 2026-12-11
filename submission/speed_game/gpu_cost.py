"""What a per-user decode speed costs on rented GPUs: a 70B-class model on H100s.

A roofline-style model of one decode step with tensor-parallel degree n and batch B:

    t = W/(n*BW)          read the weights (memory bound)
      + B*KV/(n*BW)       read each user's KV cache
      + B*F/(n*FLOPS)     the matmuls (matter only at large B)
      + C_TP*(n > 1)      all-reduce and launch overhead per step with tensor parallelism

per-user speed = 1/t and cost per token = n * (GPU price per second) * t / B, assuming the
other B-1 slots are filled by other users (as a provider's would be). Weights and every
user's KV cache must fit in the GPUs' memory. The cheapest setup for each speed is all on
8 GPUs (TP8): fewer GPUs can't hold enough KV cache to batch.

Rough inputs, not measurements: the shape is the point. Speed per user rises from ~35 tok/s
at batch 256 to ~179 tok/s at batch 1, while price per token rises ~50x, 13x of it in the
last 24% of speed (144 -> 179 tok/s).
"""

from __future__ import annotations

W_GB = 70.0                                  # 70B parameters at FP8
BW_GB_S = 2500.0                             # effective HBM bandwidth per H100 (3.35 TB/s peak)
CTX = 8192                                   # tokens of context per user
KV_GB = 80 * 8 * 128 * 2 * CTX / 1e9         # layers x KV heads x head dim x (K,V) x 1 byte x ctx = 1.34 GB
F_GFLOP = 140.0                              # 2 x parameters per token
FLOPS_G = 800e3                              # effective FP8 GFLOP/s per H100
C_TP = 0.002                                 # s per step of tensor-parallel overhead
MEM_GB = 72.0                                # usable memory per H100
PRICE_PER_GPU_H = 3.0                        # $ per H100-hour (2026 market median ~ $2.9-3.9)


def setup(n: int, batch: int) -> dict | None:
    """Speed and price of one tensor-parallel degree and batch size, or None if it doesn't fit."""
    if W_GB / n + batch * KV_GB / n > MEM_GB:
        return None
    t = W_GB / (n * BW_GB_S) + batch * KV_GB / (n * BW_GB_S) + batch * F_GFLOP / (n * FLOPS_G) + (C_TP if n > 1 else 0.0)
    return {"gpus": n, "batch": batch, "tok_s": 1 / t, "usd_per_m": n * PRICE_PER_GPU_H / 3600 * t / batch * 1e6}


def menu(batches=(256, 64, 16, 4, 1), gpus: int = 8) -> list[dict]:
    """The speed choices offered in the game: one per batch size, slowest first."""
    return [setup(gpus, b) for b in batches]

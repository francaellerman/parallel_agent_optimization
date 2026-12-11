from __future__ import annotations

W_GB = 70.0                                  # 70B parameters at FP8
BW_GB_S = 2500.0
CTX = 8192                                   # tokens of context per user
KV_GB = 80 * 8 * 128 * 2 * CTX / 1e9
F_GFLOP = 140.0
FLOPS_G = 800e3                              # effective FP8 GFLOP/s per H100
C_TP = 0.002
MEM_GB = 72.0                                # usable memory per H100
PRICE_PER_GPU_H = 3.0


def setup(n: int, batch: int) -> dict | None:
    if W_GB / n + batch * KV_GB / n > MEM_GB:
        return None
    t = W_GB / (n * BW_GB_S) + batch * KV_GB / (n * BW_GB_S) + batch * F_GFLOP / (n * FLOPS_G) + (C_TP if n > 1 else 0.0)
    return {"gpus": n, "batch": batch, "tok_s": 1 / t, "usd_per_m": n * PRICE_PER_GPU_H / 3600 * t / batch * 1e6}


def menu(batches=(256, 64, 16, 4, 1), gpus: int = 8) -> list[dict]:
    return [setup(gpus, b) for b in batches]

"""Small explicit registry for v2 and frozen-v1 comparison strategies."""
from __future__ import annotations


V2_STRATEGY_REGISTRY = {
    "v2_full": "thompson",
    "v2_ucb": "ucb",
    "v2_no_position": "thompson_no_position",
    "v2_no_meta": "thompson_no_meta",
    "v2_no_mixture": "thompson_single_orientation",
}

V1_STRATEGY_REGISTRY = {
    "v1_full": "adaptive_full",
    "v1_greedy": "adaptive_greedy",
    "random": "random",
    "zeroshot_esm_oracle_sign": "zeroshot_oracle_sign",
    "zeroshot_esm_naive_sign": "zeroshot_naive_sign",
}

STRATEGY_REGISTRY = {**V2_STRATEGY_REGISTRY, **V1_STRATEGY_REGISTRY}


def registered_strategies() -> tuple[str, ...]:
    """Return registered strategy names in stable alphabetical order."""
    return tuple(sorted(STRATEGY_REGISTRY))

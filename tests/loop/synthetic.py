"""Deterministic synthetic assay fixture generator used only by loop tests."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from xynapse.loop.columns import MUTATION_KEY_COLUMNS, TARGETS
from xynapse.loop.features import FeatureTransformer
from xynapse.loop.schema import CANONICAL_AA, LoopInputError

_DEFAULT_SETTINGS = {
    "sequence_length": 20,
    "hot_position_fraction": 0.10,
    "hot_position_amplitude": 0.85,
    "position_effect_scale": 0.18,
    "position_latent_scale": 0.45,
    "ddg_noise_scale": 0.25,
    "probability_logit_noise_scale": 0.30,
    "esm_llr_noise_scale": 0.40,
    "esm_wt_logp_mean": -2.0,
    "esm_wt_logp_scale": 0.65,
    "feature_noise_scale": 0.25,
    "position_feature_noise_scale": 0.20,
    "position_min_scale": 0.35,
    "residual_sparsity_quantile": 0.65,
    "residual_effect_scale": 0.42,
    "anchor_effect_scale": 0.95,
    "heteroscedastic_noise_floor": 0.28,
    "heteroscedastic_noise_scale": 0.18,
}


class SyntheticDataError(LoopInputError):
    """Synthetic generator settings cannot produce a valid candidate pool."""


@dataclass(frozen=True)
class SyntheticAssay:
    assay_id: str
    target: str
    candidate_pool: pd.DataFrame
    feature_matrix: np.ndarray
    feature_names: tuple[str, ...]
    anchor_values: np.ndarray
    labels: Mapping[tuple[str, int, str, str], float]
    true_direction_sign: int
    data_origin: str = "SYNTHETIC"


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def make_synthetic_assay(
    seed: int,
    *,
    sequence_length: int | None = None,
    assay_id: str | None = None,
    target: str = "stability",
    inverted: bool = False,
    config: Mapping[str, Any] | None = None,
) -> SyntheticAssay:
    """Generate a labeled synthetic pool with anchor, residual, position, and noise effects.

    Feature values are deliberately planted test fixtures; they are not frozen-model
    outputs or biological labels. This module is imported only from tests.
    """
    if type(seed) is not int or seed < 0:
        raise SyntheticDataError(f"seed must be a non-negative integer, got {seed!r}")
    if config is not None and not isinstance(config, Mapping):
        raise SyntheticDataError("test fixture settings must be a mapping")
    settings = dict(_DEFAULT_SETTINGS)
    if config is not None:
        settings.update(config)
    if sequence_length is None:
        sequence_length = settings["sequence_length"]
    if type(sequence_length) is not int or sequence_length < 2:
        raise SyntheticDataError(f"sequence_length must be an integer of at least two, got {sequence_length!r}")
    if not isinstance(target, str) or target not in TARGETS:
        raise SyntheticDataError(f"target must be one of {sorted(TARGETS)}, got {target!r}")
    rng = np.random.default_rng(seed)
    protein_id = assay_id or f"SYNTH-{target.upper()}-{seed:04d}"
    if not protein_id.strip():
        raise SyntheticDataError("assay_id must be non-empty")
    sequence = rng.choice(list(CANONICAL_AA), size=sequence_length, replace=True)
    rows: list[tuple[str, int, str, str]] = []
    for position, wt in enumerate(sequence, start=1):
        for mutant in CANONICAL_AA:
            if mutant != wt:
                rows.append((protein_id, position, str(wt), mutant))
    pool = pd.DataFrame(rows, columns=MUTATION_KEY_COLUMNS)
    n_candidates = len(pool)
    position = pool["position"].to_numpy(dtype=int)
    wt_indices = np.fromiter((CANONICAL_AA.index(value) for value in pool["wt"]), dtype=int)
    mut_indices = np.fromiter((CANONICAL_AA.index(value) for value in pool["mut"]), dtype=int)

    aa_properties = np.linspace(-1.0, 1.0, len(CANONICAL_AA))
    delta_property = aa_properties[mut_indices] - aa_properties[wt_indices]
    latent_anchor = rng.normal(size=n_candidates)
    position_effect = rng.normal(scale=settings["position_effect_scale"], size=sequence_length)
    hot_count = max(1, int(math.ceil(settings["hot_position_fraction"] * sequence_length)))
    hot_positions = rng.choice(sequence_length, size=hot_count, replace=False)
    position_effect[hot_positions] += rng.normal(loc=0.0, scale=settings["hot_position_amplitude"], size=hot_count)
    position_latent = rng.normal(scale=settings["position_latent_scale"], size=sequence_length)

    pool["ddg_pred"] = latent_anchor + rng.normal(scale=settings["ddg_noise_scale"], size=n_candidates)
    probability_logit = latent_anchor + rng.normal(scale=settings["probability_logit_noise_scale"], size=n_candidates)
    pool["p_impact"] = _sigmoid(probability_logit)
    pool["esm_llr"] = latent_anchor + rng.normal(scale=settings["esm_llr_noise_scale"], size=n_candidates)
    pool["esm_wt_logp"] = rng.normal(loc=settings["esm_wt_logp_mean"], scale=settings["esm_wt_logp_scale"], size=n_candidates)
    pool["esm_mut_logp"] = pool["esm_wt_logp"].to_numpy() + pool["esm_llr"].to_numpy()
    pool["blosum62"] = 4.0 - np.abs(mut_indices - wt_indices) + rng.normal(scale=settings["feature_noise_scale"], size=n_candidates)
    pool["d_hydropathy"] = delta_property
    pool["d_volume"] = (mut_indices - wt_indices) / max(1, len(CANONICAL_AA) - 1)
    pool["d_charge"] = np.sign(delta_property) * ((mut_indices + wt_indices) % 3)
    pool["esm_pos_mean_llr"] = position_latent[position - 1] + rng.normal(scale=settings["position_feature_noise_scale"], size=n_candidates)
    pool["esm_pos_min_llr"] = position_latent[position - 1] - np.abs(rng.normal(scale=settings["position_min_scale"], size=n_candidates))
    pool["rel_position"] = (position - 1) / max(1, sequence_length - 1)

    design = FeatureTransformer(target).fit_transform(pool)
    anchor_name = "ddg_pred" if target == "stability" else "logit_p_impact"
    anchor_index = design.feature_names.index(anchor_name)
    anchor_standardized = design.matrix[:, anchor_index]
    residual = design.matrix[:, design.residual_indices]
    coefficients = rng.normal(size=residual.shape[1])
    if coefficients.size:
        coefficients[np.abs(coefficients) < np.quantile(np.abs(coefficients), settings["residual_sparsity_quantile"])] = 0.0
        residual_effect = residual @ coefficients / max(1.0, float(np.linalg.norm(coefficients)))
    else:
        residual_effect = np.zeros(n_candidates)
    noise_scale = settings["heteroscedastic_noise_floor"] + settings["heteroscedastic_noise_scale"] * np.abs(anchor_standardized)
    sign = -1 if inverted else 1
    labels_array = (
        sign * (settings["anchor_effect_scale"] * anchor_standardized)
        + settings["residual_effect_scale"] * residual_effect
        + position_effect[position - 1]
        + rng.normal(scale=noise_scale, size=n_candidates)
    )
    keys = tuple(pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None))
    label_map = {tuple(key): float(value) for key, value in zip(keys, labels_array)}
    primary_anchor = (
        pool["ddg_pred"].to_numpy(dtype=float)
        if target == "stability"
        else np.log(np.clip(pool["p_impact"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6))
             - np.log1p(-np.clip(pool["p_impact"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6))
    )
    return SyntheticAssay(
        assay_id=protein_id,
        target=target,
        candidate_pool=pool.loc[:, list(MUTATION_KEY_COLUMNS)].copy(),
        feature_matrix=design.matrix.copy(),
        feature_names=design.feature_names,
        anchor_values=primary_anchor,
        labels=label_map,
        true_direction_sign=sign,
    )

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from xynapse.loop.schema import CANONICAL_AA
from xynapse.loop.v2.config import load_v2_config
from xynapse.loop.v2.features_v2 import FeatureMatrices, build_feature_matrices
from xynapse.loop.v2.meta import MetaPrior


@pytest.fixture
def v2_fixture() -> dict[str, object]:
    rows: list[dict[str, object]] = []
    amino_acids = tuple(CANONICAL_AA)
    for position in range(1, 6):
        wt = amino_acids[position]
        mutants = [aa for aa in amino_acids if aa != wt][:4]
        for mutant_index, mutant in enumerate(mutants):
            anchor = float(position * 0.7 + mutant_index * 0.31)
            rows.append({
                "protein_id": "PTEST",
                "position": position,
                "wt": wt,
                "mut": mutant,
                "esm_llr": anchor,
                "esm_wt_logp": -1.0 - 0.1 * position,
                "esm_mut_logp": -1.2 + 0.08 * mutant_index,
                "blosum62": float(5 - mutant_index),
                "d_hydropathy": float(mutant_index - 1.5),
                "d_volume": float(0.2 * position - mutant_index),
                "d_charge": float((mutant_index % 3) - 1),
                "esm_pos_mean_llr": anchor - 0.3,
                "esm_pos_min_llr": anchor - 0.8,
                "rel_position": position / 5.0,
            })
    pool = pd.DataFrame.from_records(rows)
    features: FeatureMatrices = build_feature_matrices(pool, track="L")
    theta = np.zeros(len(features.feature_names), dtype=np.float64)
    theta[features.feature_names.index("esm_llr")] = 0.8
    prior = MetaPrior(
        theta=theta,
        tau_A=1.4,
        tau_R=2.5,
        tau_P=1.8,
        sigma2=0.4,
        pi_positive=0.5,
        feature_names=features.feature_names,
        anchor_indices=features.anchor_indices,
        residual_indices=features.residual_indices,
        anchor_index=features.feature_names.index("esm_llr"),
        training_assay_ids=("train-assay",),
        training_protein_ids=("PTRAIN",),
        training_cluster_ids=("cluster-train",),
        orientation_responsibilities={"train-assay": 0.8},
        response_standardization={"train-assay": {"n_labels": len(pool), "mean": 0.0, "sd": 1.0}},
        log_likelihood_trace=(0.0,),
        jitter_records=(),
        iterations=0,
        converged=True,
        exclusion_protein_sha256="1" * 64,
        exclusion_cluster_sha256="2" * 64,
        config_hash=None,
        dataset_checksums={},
    )
    labels = {
        key: float(1.7 * features.X[index, 0] + 0.18 * ((index % 3) - 1))
        for index, key in enumerate(features.row_keys)
    }
    config = deepcopy(load_v2_config())
    config["batch_size"] = 4
    config["rounds"] = 3
    return {
        "pool": pool,
        "features": features,
        "prior": prior,
        "labels": labels,
        "config": config,
    }

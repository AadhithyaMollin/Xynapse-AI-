"""Single source of truth for pipeline columns consumed by the Lab Loop."""
from __future__ import annotations

MUTATION_KEY_COLUMNS = ("protein_id", "position", "wt", "mut")
OBSERVATION_VALUE_COLUMN = "value"
OBSERVATION_REQUIRED_COLUMNS = MUTATION_KEY_COLUMNS + (OBSERVATION_VALUE_COLUMN,)

PREDICTION_REQUIRED_COLUMNS = MUTATION_KEY_COLUMNS + ("ddg_pred", "p_impact")
TIER1_FEATURE_COLUMNS = (
    "esm_llr",
    "esm_wt_logp",
    "esm_mut_logp",
    "blosum62",
    "d_hydropathy",
    "d_volume",
    "d_charge",
    "esm_pos_mean_llr",
    "esm_pos_min_llr",
    "rel_position",
    "wt",
    "mut",
)
NUMERIC_FEATURE_COLUMNS = tuple(
    column for column in TIER1_FEATURE_COLUMNS if column not in {"wt", "mut"}
)
CATEGORICAL_FEATURE_COLUMNS = ("wt", "mut")
FEATURE_REQUIRED_COLUMNS = tuple(dict.fromkeys(MUTATION_KEY_COLUMNS + TIER1_FEATURE_COLUMNS))

ANCHOR_COLUMN_BY_TARGET = {
    "stability": "ddg_pred",
    "function": "p_impact",
}
TARGETS = frozenset(ANCHOR_COLUMN_BY_TARGET)
OBJECTIVES = frozenset({"maximize", "minimize"})

"""Deterministic, label-free Tier-1 feature preparation for assay adaptation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .columns import (
    ANCHOR_COLUMN_BY_TARGET,
    MUTATION_KEY_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    TARGETS,
    TIER1_FEATURE_COLUMNS,
)
from .schema import CANONICAL_AA, LoopInputError


class FeaturePreparationError(LoopInputError):
    """Candidate features cannot be converted to the frozen adapter design."""


@dataclass(frozen=True)
class FeatureDesign:
    matrix: np.ndarray
    anchor_indices: tuple[int, ...]
    residual_indices: tuple[int, ...]
    feature_names: tuple[str, ...]
    imputed_counts: dict[str, int]
    all_nan_columns: tuple[str, ...]
    constant_columns: tuple[str, ...]


class FeatureTransformer:
    """Fit median imputation and standardization on the candidate pool only."""

    def __init__(self, target: str, *, logit_clip: float = 1e-6) -> None:
        if not isinstance(target, str) or target not in TARGETS:
            raise FeaturePreparationError(f"target must be one of {sorted(TARGETS)}, got {target!r}")
        try:
            clip = float(logit_clip)
        except (TypeError, ValueError, OverflowError) as exc:
            raise FeaturePreparationError(f"logit_clip must be numeric and in (0, 0.5), got {logit_clip!r}") from exc
        if not np.isfinite(clip) or not 0.0 < clip < 0.5:
            raise FeaturePreparationError(f"logit_clip must be finite and in (0, 0.5), got {logit_clip!r}")
        self.target = target
        self.logit_clip = clip
        self._fitted = False

    def _validate_pool(self, pool: pd.DataFrame) -> None:
        if not isinstance(pool, pd.DataFrame):
            raise FeaturePreparationError(f"candidate pool must be a pandas DataFrame, got {type(pool).__name__}")
        if pool.empty:
            raise FeaturePreparationError("candidate pool is empty; pool statistics cannot be fitted")
        missing_keys = [column for column in MUTATION_KEY_COLUMNS if column not in pool.columns]
        if missing_keys:
            raise FeaturePreparationError(f"candidate pool is missing mutation-key columns {missing_keys}")
        required_features = [column for column in TIER1_FEATURE_COLUMNS if column not in pool.columns]
        required_outputs = [column for column in ("ddg_pred", "p_impact") if column not in pool.columns]
        if required_features or required_outputs:
            raise FeaturePreparationError(
                f"candidate pool is missing feature/output columns {required_features + required_outputs}"
            )
        duplicated = pool.duplicated(list(MUTATION_KEY_COLUMNS), keep=False)
        if duplicated.any():
            key = pool.loc[duplicated, list(MUTATION_KEY_COLUMNS)].iloc[0].to_dict()
            raise FeaturePreparationError(f"candidate pool contains duplicate mutation key {key}")

    def _canonical_order(self, pool: pd.DataFrame) -> list[int]:
        keys: list[tuple[str, int, str, str]] = []
        for row_number, row in enumerate(pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None)):
            protein, position, wt, mutant = row
            if not isinstance(position, (int, np.integer)) or isinstance(position, (bool, np.bool_)):
                raise FeaturePreparationError(
                    f"candidate row {row_number}: position must be an integer, got {position!r}"
                )
            numeric_position = int(position)
            keys.append((str(protein), numeric_position, str(wt), str(mutant)))
        return sorted(range(len(keys)), key=keys.__getitem__)

    def _raw_features(self, pool: pd.DataFrame) -> tuple[np.ndarray, tuple[str, ...], dict[str, int], tuple[str, ...]]:
        self._validate_pool(pool)
        primary_anchor = ANCHOR_COLUMN_BY_TARGET[self.target]
        if primary_anchor not in pool.columns:
            raise FeaturePreparationError(f"candidate pool is missing target anchor column {primary_anchor!r}")

        raw_columns: list[tuple[str, np.ndarray, str]] = []
        for output_name, source_name in (
            ("ddg_pred", "ddg_pred"),
            ("logit_p_impact", "p_impact"),
            ("esm_llr", "esm_llr"),
        ):
            if source_name not in pool.columns:
                continue
            try:
                values = pd.to_numeric(pool[source_name], errors="raise").to_numpy(dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise FeaturePreparationError(f"column {source_name!r} must be numeric: {exc}") from exc
            if np.isinf(values).any():
                row = int(np.flatnonzero(np.isinf(values))[0])
                raise FeaturePreparationError(f"row {row}, column {source_name!r} contains infinity")
            raw_columns.append((output_name, values, source_name))

        residual_numeric = [column for column in NUMERIC_FEATURE_COLUMNS if column != "esm_llr"]
        for source_name in residual_numeric:
            try:
                values = pd.to_numeric(pool[source_name], errors="raise").to_numpy(dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise FeaturePreparationError(f"column {source_name!r} must be numeric: {exc}") from exc
            if np.isinf(values).any():
                row = int(np.flatnonzero(np.isinf(values))[0])
                raise FeaturePreparationError(f"row {row}, column {source_name!r} contains infinity")
            raw_columns.append((source_name, values, source_name))

        feature_names = [name for name, _, _ in raw_columns]
        if not feature_names or feature_names[0] != "ddg_pred" and self.target == "stability":
            raise FeaturePreparationError("stability target requires ddg_pred as the primary anchor")
        if self.target == "function" and "logit_p_impact" not in feature_names:
            raise FeaturePreparationError("function target requires p_impact as the primary anchor")

        raw_numeric: list[np.ndarray] = []
        imputed_counts: dict[str, int] = {}
        all_nan_columns: list[str] = []
        for output_name, values, source_name in raw_columns:
            values = values.copy()
            missing = np.isnan(values)
            imputed_counts[output_name] = int(missing.sum())
            if missing.all():
                median = 0.0
                all_nan_columns.append(output_name)
            elif missing.any():
                median = float(np.median(values[~missing]))
            else:
                median = 0.0
            if missing.any():
                values[missing] = median
            if output_name == "logit_p_impact":
                clipped = np.clip(values, self.logit_clip, 1.0 - self.logit_clip)
                values = np.log(clipped) - np.log1p(-clipped)
            raw_numeric.append(values)

        categorical_columns: list[tuple[str, np.ndarray]] = []
        for source_name in ("wt", "mut"):
            values = pool[source_name].astype("string").to_numpy(dtype=object)
            invalid = [value for value in values if value is pd.NA or value not in CANONICAL_AA]
            if invalid:
                raise FeaturePreparationError(
                    f"column {source_name!r} contains missing or non-canonical residues: {invalid[:3]}"
                )
            for amino_acid in CANONICAL_AA:
                name = f"{source_name}={amino_acid}"
                categorical_columns.append((name, np.fromiter((value == amino_acid for value in values), dtype=float)))

        all_names = tuple(feature_names + [name for name, _ in categorical_columns])
        all_values = raw_numeric + [values for _, values in categorical_columns]
        matrix = np.column_stack(all_values).astype(np.float64, copy=False)
        if not np.isfinite(matrix).all():
            row, column = np.argwhere(~np.isfinite(matrix))[0]
            raise FeaturePreparationError(f"raw feature matrix has a non-finite value at row {row}, column {all_names[column]!r}")
        return matrix, all_names, imputed_counts, tuple(all_nan_columns)

    def fit(self, pool: pd.DataFrame) -> "FeatureTransformer":
        raw, names, imputed_counts, all_nan = self._raw_features(pool)
        order = self._canonical_order(pool)
        canonical = raw[order]
        means = np.mean(canonical, axis=0)
        scales = np.std(canonical, axis=0, ddof=0)
        constant = scales <= np.finfo(np.float64).eps
        scales[constant] = 1.0
        self.feature_names_ = names
        self.mean_ = means
        self.scale_ = scales
        self.fit_imputed_counts_ = imputed_counts
        self.all_nan_columns_ = all_nan
        self.constant_columns_ = tuple(name for name, is_constant in zip(names, constant) if is_constant)
        self._fitted = True
        return self

    def transform(self, pool: pd.DataFrame) -> FeatureDesign:
        if not self._fitted:
            raise FeaturePreparationError("FeatureTransformer must be fitted on a candidate pool before transform")
        raw, names, imputed_counts, all_nan = self._raw_features(pool)
        if names != self.feature_names_:
            raise FeaturePreparationError("candidate feature inventory changed after pool statistics were fitted")
        standardized = (raw - self.mean_) / self.scale_
        if not np.isfinite(standardized).all():
            row, column = np.argwhere(~np.isfinite(standardized))[0]
            raise FeaturePreparationError(
                f"standardized feature matrix is non-finite at row {row}, column {self.feature_names_[column]!r}"
            )
        anchor_count = len([name for name in names if name in {"ddg_pred", "logit_p_impact", "esm_llr"}])
        return FeatureDesign(
            matrix=standardized,
            anchor_indices=tuple(range(anchor_count)),
            residual_indices=tuple(range(anchor_count, len(names))),
            feature_names=names,
            imputed_counts=imputed_counts,
            all_nan_columns=all_nan,
            constant_columns=self.constant_columns_,
        )

    def fit_transform(self, pool: pd.DataFrame) -> FeatureDesign:
        return self.fit(pool).transform(pool)

    def metadata(self) -> dict[str, Any]:
        if not self._fitted:
            raise FeaturePreparationError("FeatureTransformer is not fitted")
        return {
            "target": self.target,
            "feature_names": list(self.feature_names_),
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "fit_imputed_counts": dict(self.fit_imputed_counts_),
            "all_nan_columns": list(self.all_nan_columns_),
            "constant_columns": list(self.constant_columns_),
            "logit_clip": self.logit_clip,
        }

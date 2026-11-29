"""Independent read-only EF@B check for saved real test checkpoints.

Reads only the processed assay-label Parquet files and saved checkpoint query keys.
It never invokes the acquisition engine or writes output files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_labels(path: Path, target: str, protein_id: str, assay_id: str) -> dict[tuple[str, int, str, str], float]:
    value_column = "score_norm" if target == "function" else "ddg"
    required = ["protein_id", "position", "wt", "mut", "split_id", value_column]
    if target == "function":
        required.append("assay_id")
    frame = pd.read_parquet(path, columns=required)
    frame = frame.loc[frame["protein_id"].astype(str).eq(protein_id)]
    if target == "function":
        frame = frame.loc[frame["assay_id"].astype(str).eq(assay_id)]
    frame = frame.loc[frame["split_id"].astype(str).eq("test")]
    if frame.empty:
        raise ValueError(f"No test labels for protein={protein_id!r}, assay={assay_id!r} in {path}")
    result: dict[tuple[str, int, str, str], float] = {}
    for row in frame.itertuples(index=False, name=None):
        values = dict(zip(required, row))
        key = (str(values["protein_id"]), int(values["position"]), str(values["wt"]), str(values["mut"]))
        value = float(values[value_column])
        if not math.isfinite(value):
            raise ValueError(f"Non-finite assay label for key={key!r} in {path}")
        if key in result:
            raise ValueError(f"Duplicate mutation key={key!r} in assay labels {path}")
        result[key] = value
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="External verified data root containing processed/")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    data = args.data_root.resolve() / "processed"
    checkpoint_dir = repo / "reports/loop/checkpoints/test-episodes"
    label_paths = {
        "function": data / "labels_function.parquet",
        "stability": data / "labels_ddg.parquet",
    }
    expected_label_key = {
        "function": "processed:labels_function.parquet",
        "stability": "processed:labels_ddg.parquet",
    }
    checksums: dict[str, str] = {}
    labels: dict[tuple[str, str], dict[tuple[str, int, str, str], float]] = {}
    total = 0
    max_difference = -1.0
    worst: tuple[str, float, float] | None = None
    differences_over_tolerance = 0

    for checkpoint_path in sorted(checkpoint_dir.glob("*.json")):
        wrapper: dict[str, Any] = json.loads(checkpoint_path.read_text())
        episode = wrapper["episode"]
        target = str(episode["target"])
        assay_id = str(episode["assay_id"])
        protein_id = str(episode.get("protein_id", assay_id))
        if target not in label_paths:
            raise ValueError(f"Unknown target={target!r} in {checkpoint_path}")
        label_path = label_paths[target]
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing labels for {target}: {label_path}")
        if str(label_path) not in checksums:
            checksums[str(label_path)] = sha256(label_path)
        actual_checksum = checksums[str(label_path)]
        expected_checksum = episode["dataset_checksums"][expected_label_key[target]]
        if actual_checksum != expected_checksum:
            raise ValueError(
                f"Label SHA-256 mismatch for {label_path}: expected {expected_checksum}, got {actual_checksum}"
            )
        cache_key = (target, assay_id)
        if cache_key not in labels:
            labels[cache_key] = read_labels(label_path, target, protein_id, assay_id)
        pool_labels = labels[cache_key]
        expected_pool_size = int(episode["pool"]["n_intersection"])
        if len(pool_labels) != expected_pool_size:
            raise ValueError(
                f"Label/pool intersection mismatch for {assay_id}: labels={len(pool_labels)}, "
                f"checkpoint intersection={expected_pool_size} ({checkpoint_path})"
            )

        q = float(episode["metrics"]["q"])
        objective = str(episode["objective"])
        if objective not in {"maximize", "minimize"}:
            raise ValueError(f"Invalid objective={objective!r} in {checkpoint_path}")
        sign = 1.0 if objective == "maximize" else -1.0
        flip = -1.0 if episode["condition"] == "sign_flipped" else 1.0
        ordered = sorted(
            pool_labels,
            key=lambda key: (-sign * flip * pool_labels[key], key),
        )
        top_count = max(1, math.ceil(q * len(ordered)))
        if top_count != int(episode["pool"]["top_q_count"]):
            raise ValueError(f"Top-q size mismatch for {assay_id} in {checkpoint_path}")
        top_keys = set(ordered[:top_count])

        rounds = episode["rounds"]
        queried = [
            (str(key[0]), int(key[1]), str(key[2]), str(key[3]))
            for round_record in rounds
            for key in round_record["batch_keys"]
        ]
        if len(queried) != int(episode["metrics"]["n_queried"]):
            raise ValueError(f"Queried-key count mismatch in {checkpoint_path}")
        if len(set(queried)) != len(queried):
            raise ValueError(f"Duplicate queried mutation key in {checkpoint_path}")
        missing = [key for key in queried if key not in pool_labels]
        if missing:
            raise ValueError(f"Queried keys absent from checksum-verified labels in {checkpoint_path}: {missing[:3]}")
        hits = sum(key in top_keys for key in queried)
        recomputed = (hits / len(queried)) / q
        saved = float(episode["metrics"]["EF@B"])
        difference = abs(recomputed - saved)
        if difference > 1e-12:
            differences_over_tolerance += 1
        if difference > max_difference:
            max_difference = difference
            worst = (checkpoint_path.name, recomputed, saved)
        total += 1

    if total == 0:
        raise ValueError(f"No saved test checkpoints found under {checkpoint_dir}")
    print(f"checkpoint_dir={checkpoint_dir}")
    print(f"data_root={args.data_root.resolve()}")
    for path, digest in sorted(checksums.items()):
        print(f"verified_label_sha256 {path} {digest}")
    print(f"episodes_checked={total}")
    print(f"differences_over_1e-12={differences_over_tolerance}")
    print(f"max_abs_difference={max_difference:.17g}")
    print(f"worst_episode={worst[0] if worst else 'none'}")
    if worst:
        print(f"worst_recomputed_EF@B={worst[1]:.17g}")
        print(f"worst_saved_EF@B={worst[2]:.17g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

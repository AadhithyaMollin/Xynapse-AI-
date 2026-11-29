from __future__ import annotations

import hashlib

from scripts.loop_v2_preregister import _assignments, _cluster_assignments, _outputs
from scripts.loop_v2_preregister import _read_json, COMPUTE_PLAN, INVENTORY, REGISTRATION


def test_cluster_assignment_is_deterministic_and_keeps_clusters_together() -> None:
    rows = [
        {"assay_id": f"assay-{index}", "cluster_id": f"cluster-{index}"}
        for index in range(10)
    ]
    rows.extend([
        {"assay_id": "assay-shared-a", "cluster_id": "cluster-shared"},
        {"assay_id": "assay-shared-b", "cluster_id": "cluster-shared"},
    ])

    assignments, dev_clusters = _cluster_assignments(rows)
    reversed_assignments, reversed_dev_clusters = _cluster_assignments(list(reversed(rows)))
    clusters = {row["cluster_id"] for row in rows}
    expected_dev = set(sorted(
        clusters,
        key=lambda cluster: (
            hashlib.sha256(cluster.encode("utf-8")).hexdigest(), cluster
        ),
    )[: int(0.30 * len(clusters))])

    assert assignments == reversed_assignments
    assert dev_clusters == reversed_dev_clusters == expected_dev
    assert len(dev_clusters) == int(0.30 * len(clusters))
    assert assignments["assay-shared-a"] == assignments["assay-shared-b"]


def test_preregistered_assignments_match_committed_v4_artifacts() -> None:
    inventory = _read_json(INVENTORY)
    compute_plan = _read_json(COMPUTE_PLAN)

    assignments, summary = _assignments(inventory, compute_plan)

    assert assignments["stability"]
    assert assignments["function"]
    assert set(summary) == {"stability", "function"}
    assert all(
        set(mapping.values()) == {"D", "C"}
        for mapping in assignments.values()
    )


def test_preregistration_outputs_are_deterministic_and_current() -> None:
    for path, expected in _outputs():
        assert path.is_file()
        assert path.read_text(encoding="utf-8") == expected


def test_ef_ceiling_uses_each_assays_available_query_budget() -> None:
    registration = _read_json(REGISTRATION)
    inventory = _read_json(INVENTORY)
    primary = registration["plan"]["primary"]
    budget = primary["ef_budget"]
    expected_short_pools = [
        {
            "target": row["target"],
            "assay_id": row["assay_id"],
            "pool_size": row["n_intersection"],
            "stage": registration["assay_assignments"][row["target"]][row["assay_id"]],
        }
        for row in inventory["assays"]
        if row["n_intersection"] < budget
    ]

    assert primary["below_budget_assays"] == expected_short_pools
    assert "min(nominal B, scored-intersection pool size)" in primary["effective_budget_rule"]
    assert "B_i = min(B, n_intersection)" in primary["definition"]

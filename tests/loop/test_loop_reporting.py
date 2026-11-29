from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import make_loop_report as report

ROOT = Path(__file__).resolve().parents[2]


def test_readme_loop_append_preserves_original_prefix_exactly() -> None:
    original = "# Project\n\nExisting content.\n"
    rendered = report._readme_with_block(original, "Generated block")

    assert rendered.startswith(original)
    assert rendered[len(original):] == "<!-- LOOP:BEGIN -->\n\nGenerated block\n\n<!-- LOOP:END -->\n"


def test_demo_script_interpolates_real_comparisons_from_aggregate() -> None:
    aggregate = json.loads((ROOT / "reports/loop/aggregated.json").read_text(encoding="utf-8"))
    demo = report.render_demo_script(aggregate)

    for target in ("function", "stability"):
        for baseline in ("random", "zeroshot_oracle_sign"):
            expected = report._wins_line(report._comparison(aggregate, target, "as_is", baseline))
            assert expected in demo
    assert "_wins_line(" not in demo
    assert "{_wins_line" not in demo


def test_per_seed_curve_bootstrap_is_assay_equal_and_bitwise_deterministic() -> None:
    episodes = []
    for assay_id, values in (("assay-a", (0.0, 2.0)), ("assay-b", (10.0, 14.0, 18.0))):
        for seed, value in enumerate(values):
            episodes.append({
                "assay_id": assay_id,
                "condition": "as_is",
                "strategy": "adaptive_full",
                "target": "function",
                "rounds": [{"hits_in_top_q": value}],
            })

    first = report._curve_point(
        episodes, "function", "as_is", "adaptive_full", "hits_in_top_q", 0, 500, 17
    )
    second = report._curve_point(
        episodes, "function", "as_is", "adaptive_full", "hits_in_top_q", 0, 500, 17
    )

    assert first == second
    assert first is not None
    assert first[0] == pytest.approx(7.5)
    assert first[1] <= first[0] <= first[2]
    assert first[1] < first[2]


def test_direction_correct_boolean_is_renderable_as_a_curve_value() -> None:
    episode = {"rounds": [{"direction_correct": True, "interval_coverage_unqueried": 0.8}]}

    assert report._metric_at_round(episode, "direction_correct", 0) == 1.0
    assert report._metric_at_round(episode, "interval_coverage_unqueried", 0) == 0.8
    assert report._metric_at_round(episode, "direction_correct", 1) is None


def test_rendered_documents_use_real_aggregate_and_keep_readme_scope() -> None:
    original_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rendered = report.render_documents(ROOT)
    readme = rendered["README.md"]
    aggregate = json.loads((ROOT / "reports/loop/aggregated.json").read_text(encoding="utf-8"))

    assert readme.count(report.README_BEGIN) == 1
    assert readme.count(report.README_END) == 1
    if report.README_BEGIN in original_readme:
        original_prefix = original_readme.split(report.README_BEGIN, 1)[0]
        original_suffix = original_readme.split(report.README_END, 1)[1]
    else:
        original_prefix = original_readme
        original_suffix = ""
    assert readme.split(report.README_BEGIN, 1)[0] == original_prefix
    rendered_suffix = readme.split(report.README_END, 1)[1]
    assert rendered_suffix == (original_suffix if report.README_END in original_readme else "\n")
    assert aggregate["data_origin"] == "REAL"
    assert "synthetic" not in rendered["README_BLOCK"].lower()
    assert "does not consistently beat" not in rendered["README_BLOCK"].lower()
    assert "undefined" not in rendered["reports/loop/LOOP_REPORT.md"].lower()

#!/usr/bin/env python3
"""Render the generated-pool section of DATA_INVENTORY.md from its JSON source."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BEGIN = "<!-- LOOP:GENERATED-POOLS:BEGIN -->"
END = "<!-- LOOP:GENERATED-POOLS:END -->"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class InventoryRenderError(ValueError):
    """The inventory JSON or generated Markdown block is invalid."""


def _cell(value: Any) -> str:
    text = str(value).replace("|", "\\|").replace("\n", " ")
    return f"`{text}`"


def render_block(inventory: dict[str, Any]) -> str:
    rows = inventory.get("pipeline_generated_pools")
    if not isinstance(rows, list) or not rows:
        raise InventoryRenderError("DATA_INVENTORY.json has no pipeline_generated_pools entries")
    ordered = sorted(rows, key=lambda row: (str(row.get("target")), str(row.get("protein_id"))))
    lines = [
        "## Frozen-model-generated held-out candidate pools",
        "",
        "This table is rendered from `DATA_INVENTORY.json`. Each pool was generated from the checksum-verified Tier-1 feature table using the checked-in frozen model bundle; row and file hashes are verified by the pool loader.",
        "",
        "| Protein ID | Target | Split | Prediction rows | Predictions SHA-256 | Features SHA-256 | Model-manifest SHA-256 | Provenance record | Source |",
        "|---|---|---|---:|---|---|---|---|---|",
    ]
    required = (
        "protein_id", "target", "split", "prediction_rows", "predictions_sha256",
        "features_sha256", "model_artifact_manifest_sha256", "provenance_path", "source",
    )
    for index, row in enumerate(ordered):
        if not isinstance(row, dict):
            raise InventoryRenderError(f"pipeline_generated_pools[{index}] must be an object")
        missing = [field for field in required if field not in row]
        if missing:
            raise InventoryRenderError(f"pipeline_generated_pools[{index}] is missing fields {missing}")
        for checksum_field in ("predictions_sha256", "features_sha256", "model_artifact_manifest_sha256"):
            if not isinstance(row[checksum_field], str) or not _SHA256.fullmatch(row[checksum_field]):
                raise InventoryRenderError(
                    f"pipeline_generated_pools[{index}].{checksum_field} must be a lowercase SHA-256 digest"
                )
        if type(row["prediction_rows"]) is not int or row["prediction_rows"] < 1:
            raise InventoryRenderError(f"pipeline_generated_pools[{index}].prediction_rows must be positive")
        lines.append("| " + " | ".join(_cell(row[field]) for field in required) + " |")
    return "\n".join(lines)


def update_markdown(markdown_path: Path, generated: str, *, check: bool) -> None:
    try:
        original = markdown_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InventoryRenderError(f"{markdown_path}: cannot read Markdown: {exc}") from exc
    if original.count(BEGIN) != 1 or original.count(END) != 1 or original.index(BEGIN) > original.index(END):
        raise InventoryRenderError(f"{markdown_path}: expected one ordered generated-pools marker pair")
    prefix, remainder = original.split(BEGIN, 1)
    _, suffix = remainder.split(END, 1)
    expected = f"{prefix}{BEGIN}\n\n{generated}\n\n{END}{suffix}"
    if check:
        if expected != original:
            raise InventoryRenderError(f"{markdown_path}: generated pool section is stale; rerun without --check")
        return
    markdown_path.write_text(expected, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / "docs/loop/DATA_INVENTORY.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "docs/loop/DATA_INVENTORY.md")
    parser.add_argument("--check", action="store_true", help="fail if the generated Markdown block is stale")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        payload = json.loads(args.inventory.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("data_origin") != "REAL":
            raise InventoryRenderError(f"{args.inventory}: inventory must declare data_origin REAL")
        update_markdown(args.markdown, render_block(payload), check=args.check)
    except (OSError, json.JSONDecodeError, InventoryRenderError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"updated={not args.check} markdown={args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

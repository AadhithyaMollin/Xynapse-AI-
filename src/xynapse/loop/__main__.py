"""Command-line entry point for real-data Lab Loop sessions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .state import (
    LoopStateError,
    export_state,
    ingest_state,
    initialize_state,
    propose_state,
    session_status,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m xynapse.loop", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="start a session from a provenance-verified real pool")
    init.add_argument("--pool", required=True, help="directory or predictions/features Parquet path")
    init.add_argument("--provenance", help="pipeline_summary.json or verified inventory record")
    init.add_argument("--protein", required=True)
    init.add_argument("--target", required=True, choices=("stability", "function"))
    init.add_argument("--objective", required=True, choices=("maximize", "minimize"))
    init.add_argument("--state", required=True, help="destination resumable state JSON")
    init.add_argument(
        "--results", help="optional bring-your-own assay CSV with protein_id,position,wt,mut,value columns"
    )
    init.add_argument("--allow-partial", action="store_true", help="accept valid result rows while reporting invalid ones")

    propose = commands.add_parser("propose", help="propose and record the next real-pool batch")
    propose.add_argument("--state", required=True)
    propose.add_argument("--k", type=int, help="batch size (defaults to configs/loop.yaml)")
    propose.add_argument("--out", required=True, help="CSV destination")

    ingest = commands.add_parser("ingest", help="validate and ingest a newly measured assay CSV")
    ingest.add_argument("--state", required=True)
    ingest.add_argument("--results", required=True, help="CSV with protein_id,position,wt,mut,value columns")
    ingest.add_argument("--allow-partial", action="store_true", help="ingest valid rows and report invalid rows")

    status = commands.add_parser("status", help="show session, direction, adapter, and preview picks")
    status.add_argument("--state", required=True)

    export = commands.add_parser("export", help="copy a verified resumable state JSON")
    export.add_argument("--state", required=True)
    export.add_argument("--out", required=True)
    return parser


def _print_report(report: object) -> None:
    if getattr(report, "empty", True):
        print("Observation validation: no row errors or duplicate warnings.")
        return
    print("Observation validation report:", file=sys.stderr)
    print(report.to_string(index=False), file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "init":
            _, report = initialize_state(
                pool_path=args.pool,
                protein_id=args.protein,
                target=args.target,
                objective=args.objective,
                state_path=args.state,
                provenance_path=args.provenance,
                results_path=args.results,
                allow_partial=args.allow_partial,
            )
            if args.results:
                _print_report(report)
            print(f"Initialized {args.state} from verified real pool for {args.protein} ({args.target}).")
        elif args.command == "propose":
            batch = propose_state(args.state, k=args.k, output_path=args.out)
            print(f"Wrote {len(batch)} proposed variant(s) to {args.out}.")
        elif args.command == "ingest":
            count, report = ingest_state(args.state, args.results, allow_partial=args.allow_partial)
            _print_report(report)
            has_errors = not report.empty and bool(report["severity"].eq("error").any())
            if has_errors and not args.allow_partial:
                raise LoopStateError(
                    f"refused to ingest because {int(report['severity'].eq('error').sum())} result row(s) are invalid; "
                    "correct the CSV or pass --allow-partial after reviewing the row report"
                )
            print(f"Ingested {count} new measured variant(s).")
        elif args.command == "status":
            print(json.dumps(session_status(args.state), indent=2, sort_keys=True, allow_nan=False))
        elif args.command == "export":
            destination = export_state(args.state, args.out)
            print(f"Exported verified session state to {destination}.")
        else:
            raise LoopStateError(f"unsupported command {args.command!r}")
    except (LoopStateError, ValueError, OSError) as exc:
        report = getattr(exc, "error_report", None)
        if report is not None:
            _print_report(report)
        print(f"Lab Loop error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

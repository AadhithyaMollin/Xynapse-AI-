# Lab Loop live demo script

## Walk-through

Start in the main Xynapse AI dashboard and choose **Lab Loop** from the **Workspace** control. With the verified real PTEN pool and its recorded DMS assay selected, point out the REAL provenance badge and checksummed dataset inventory before creating a session.

Create a real-pool session, choose the objective that matches the assay, and propose the next batch. Explain the cold-start diversity selection, the reason labels, and how the exported CSV can go to an experimental team.

Upload a measured-result CSV. Show the row-level validation report, including wild-type checks and duplicate handling, then ingest valid measurements. Point to the inferred direction state and uncertainty diagnostics; do not describe an ambiguous state as resolved.

Open the live DMS-oracle demonstration only to explain the evaluation mechanism. The database labels are revealed to the selector only after a variant is proposed. Emphasize that this is a simulated query loop over measured DMS labels, not a wet-lab result.

Show the held-out comparison and say the exact truth: for function, adaptive full versus random is 2/0/0, while versus the favorable oracle-sign baseline it is 1/0/1; for stability, those comparisons are 4/0/0 and 0/0/4. The aggregate marks cross-assay inference descriptive only. Do not claim uniform superiority.

Finish on empirical coverage and the limitations panel: calibration is fit on dev data, acquisition bias invalidates split-conformal guarantees, and all predictions are computational hypotheses.

## Tough judge questions

**Did the adapter beat the strongest baseline?** Not consistently. The oracle-sign zero-shot baseline is intentionally advantaged because it knows the full assay orientation; the target-specific held-out win/tie/loss records are in `reports/loop/aggregated.json` under `aggregate_by_target.*.across_assay_comparisons`.

**Is the demo a wet-lab result?** No. It replays measured DMS database labels as a sealed simulated oracle. No experiment was performed for this evaluation.

**Why report uncertainty if coverage is imperfect?** The adapter reports posterior uncertainty and empirically measured interval coverage. The intervals are not split-conformal guarantees under acquisition-biased selection.

**What is frozen?** The Tier-1 predictors and their recorded thresholds remain unchanged. The Lab Loop only fits a per-assay Bayesian adapter over their verified outputs and user measurements.

**Where are the claims sourced?** Primary metrics and provenance are in `reports/loop/aggregated.json`; per-seed trajectories are in `reports/loop/episodes/`; frozen calibration and parameter selection are in `reports/loop/frozen_loop_params.json`.

Predictions are computational hypotheses, not experimental findings.

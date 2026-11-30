# Planned mutation checks

The Phase 11 mutation harness will apply each defect to a temporary copy of `src/xynapse/loop/`, run the named focused tests, and require at least one failure for every mutant. Mutation targets must be implemented and tests must be present before the mutation gate; a mutant is not considered killed merely because the modified source fails to import.

| Mutant | Deliberate defect | Required detector |
|---|---|---|
| UCB sign | Use `-mean` for maximize and `+mean` for minimize. | Acquisition UCB sign sanity tests for both objectives. |
| Minimize sign | Drop objective negation for minimize. | Acquisition minimize argmin test and maximize/minimize symmetry test. |
| Position off-by-one | Parse the first residue at index zero or shift positions by one. | Mutation parser 1-based boundary and round-trip tests. |
| Labeled-key leakage | Do not exclude already queried keys from candidates. | Explicit high-scoring labeled-candidate exclusion test and simulator round-trip tests. |
| Oracle leakage | Expose unqueried oracle labels to a strategy. | Sealing guard and unqueried-label permutation causality test. |
| No pool standardization | Fit feature scaling using labels or skip pool-only standardization. | Feature standardization invariance and no-label feature-preparation tests. |
| Wrong variance | Use total predictive variance rather than epistemic variance in acquisition. | Acquisition score-versus-epistemic-standard-deviation contract and rank-one variance tests. |
| No stable tie-break | Remove mutation-key ordering for equal scores. | Explicit equal-score pool-permutation test and deterministic tie tests. |
| Direction state flipped | Reverse the sign/state decision at the confidence-interval boundary. | Positive, negative, ambiguous, and insufficient direction tests. |
| EF objective swapped | Exchange maximize/minimize hit ranking in EF. | Hand-computed metric tests for both objective directions. |
| No position cap | Ignore `max_per_position` during selection. | Acquisition position-cap test. |
| No covariance update | Skip rank-one covariance updates between greedy selections. | Rank-one identity and acquisition-level sequential posterior selection tests. |

The mutation harness has been executed. `reports/loop/mutation_check.json` records each result and its focused pytest assertion evidence; only a failing test assertion counts as a kill. That JSON artifact is the authoritative mutation result, and import or collection failures do not count.

Predictions are computational hypotheses, not experimental findings.

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from xynapse.physchem import BLOSUM62
from xynapse.schema import AA


class AlignmentInputError(ValueError):
    """Raised when a sequence or alignment parameter is invalid."""


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    score: float
    aligned_source: str
    aligned_target: str
    source_to_target: tuple[int | None, ...]
    target_to_source: tuple[int | None, ...]
    local_identity: tuple[float, ...]
    global_identity: float
    coverage: float
    source_coverage: float
    target_coverage: float
    identity_matches: int
    aligned_pair_count: int
    window: int

    @property
    def aligned_wt_pairs(self) -> tuple[tuple[str, str], ...]:
        """Return each alignment-column residue pair, including gap characters."""
        return tuple(zip(self.aligned_source, self.aligned_target, strict=True))

    @property
    def alignment_columns(self) -> int:
        return len(self.aligned_source)


def _validate_sequence(sequence: str, name: str) -> str:
    if not isinstance(sequence, str):
        raise AlignmentInputError(f"{name} must be a string")
    if sequence != sequence.upper():
        raise AlignmentInputError(f"{name} must use uppercase amino-acid letters")
    invalid = sorted(set(sequence) - set(AA))
    if invalid:
        raise AlignmentInputError(f"{name} contains non-canonical residues: {invalid}")
    return sequence


def _best_three(a: float, b: float, c: float) -> tuple[float, int]:
    """Choose a maximum with a stable state priority: match, source-gap, target-gap."""
    if a >= b and a >= c:
        return a, 0
    if b >= c:
        return b, 1
    return c, 2


def _align_canonical_order(
    source: str, target: str, gap_open: float, gap_extend: float
) -> tuple[float, str, str, tuple[int | None, ...], tuple[int | None, ...]]:
    n, m = len(source), len(target)
    negative_infinity = -np.inf
    scores = np.full((3, n + 1, m + 1), negative_infinity, dtype=np.float64)
    traceback = np.full((3, n + 1, m + 1), 255, dtype=np.uint8)
    scores[0, 0, 0] = 0.0

    for i in range(1, n + 1):
        scores[1, i, 0] = gap_open + (i - 1) * gap_extend
        traceback[1, i, 0] = 0 if i == 1 else 1
    for j in range(1, m + 1):
        scores[2, 0, j] = gap_open + (j - 1) * gap_extend
        traceback[2, 0, j] = 0 if j == 1 else 2

    for i in range(1, n + 1):
        source_residue = source[i - 1]
        for j in range(1, m + 1):
            target_residue = target[j - 1]
            best, previous = _best_three(
                scores[0, i - 1, j - 1],
                scores[1, i - 1, j - 1],
                scores[2, i - 1, j - 1],
            )
            scores[0, i, j] = best + float(BLOSUM62[source_residue, target_residue])
            traceback[0, i, j] = previous

            best, previous = _best_three(
                scores[0, i - 1, j] + gap_open,
                scores[1, i - 1, j] + gap_extend,
                scores[2, i - 1, j] + gap_open,
            )
            scores[1, i, j] = best
            traceback[1, i, j] = previous

            best, previous = _best_three(
                scores[0, i, j - 1] + gap_open,
                scores[1, i, j - 1] + gap_open,
                scores[2, i, j - 1] + gap_extend,
            )
            scores[2, i, j] = best
            traceback[2, i, j] = previous

    score, state = _best_three(scores[0, n, m], scores[1, n, m], scores[2, n, m])
    aligned_source: list[str] = []
    aligned_target: list[str] = []
    source_to_target: list[int | None] = [None] * n
    target_to_source: list[int | None] = [None] * m
    i, j = n, m

    while i > 0 or j > 0:
        previous = int(traceback[state, i, j])
        if state == 0:
            if i == 0 or j == 0:
                raise RuntimeError("invalid diagonal traceback at an alignment boundary")
            aligned_source.append(source[i - 1])
            aligned_target.append(target[j - 1])
            source_to_target[i - 1] = j
            target_to_source[j - 1] = i
            i -= 1
            j -= 1
        elif state == 1:
            if i == 0:
                raise RuntimeError("invalid source-consuming traceback at an alignment boundary")
            aligned_source.append(source[i - 1])
            aligned_target.append("-")
            i -= 1
        elif state == 2:
            if j == 0:
                raise RuntimeError("invalid target-consuming traceback at an alignment boundary")
            aligned_source.append("-")
            aligned_target.append(target[j - 1])
            j -= 1
        else:
            raise RuntimeError(f"invalid traceback state {state}")
        state = previous

    return (
        float(score),
        "".join(reversed(aligned_source)),
        "".join(reversed(aligned_target)),
        tuple(source_to_target),
        tuple(target_to_source),
    )


def _local_identities(
    source: str, target: str, target_to_source: tuple[int | None, ...], window: int
) -> tuple[float, ...]:
    radius = window // 2
    identities: list[float] = []
    for target_index, _ in enumerate(target_to_source, start=1):
        left = max(1, target_index - radius)
        right = min(len(target), target_index + radius)
        paired = [
            (position, source_position)
            for position in range(left, right + 1)
            if (source_position := target_to_source[position - 1]) is not None
        ]
        if not paired:
            identities.append(0.0)
            continue
        matches = sum(
            source[source_position - 1] == target[position - 1]
            for position, source_position in paired
        )
        identities.append(float(matches / len(paired)))
    return tuple(identities)


def align_sequences(
    source: str,
    target: str,
    *,
    gap_open: float = -10.0,
    gap_extend: float = -1.0,
    window: int = 11,
) -> AlignmentResult:
    """Globally align canonical sequences with affine gaps and BLOSUM62.

    The returned maps are one-based: `target_to_source[i - 1]` gives the
    aligned source position for target position `i`, or `None` for a gap.
    Local identity uses a target-position-centered window and excludes
    unpaired gap positions from its denominator. Swapping the input sequences
    produces the inverse maps because alignment is computed in lexical order.
    Ties within that canonical order prefer diagonal, then source-gap, then
    target-gap states.
    """
    source = _validate_sequence(source, "source")
    target = _validate_sequence(target, "target")
    if not math.isfinite(gap_open) or not math.isfinite(gap_extend):
        raise AlignmentInputError("gap penalties must be finite")
    if gap_open > gap_extend or gap_extend > 0:
        raise AlignmentInputError("require gap_open <= gap_extend <= 0")
    if type(window) is not int or window < 1 or window % 2 == 0:
        raise AlignmentInputError("window must be a positive odd integer")

    swapped = target < source
    if swapped:
        core_source, core_target = target, source
    else:
        core_source, core_target = source, target

    (
        score,
        core_aligned_source,
        core_aligned_target,
        core_source_to_target,
        core_target_to_source,
    ) = _align_canonical_order(core_source, core_target, gap_open, gap_extend)

    if swapped:
        aligned_source, aligned_target = core_aligned_target, core_aligned_source
        source_to_target, target_to_source = core_target_to_source, core_source_to_target
    else:
        aligned_source, aligned_target = core_aligned_source, core_aligned_target
        source_to_target, target_to_source = core_source_to_target, core_target_to_source

    paired_positions = [position for position in target_to_source if position is not None]
    identity_matches = sum(
        source[source_position - 1] == target[target_position]
        for target_position, source_position in enumerate(target_to_source)
        if source_position is not None
    )
    aligned_pair_count = len(paired_positions)
    global_identity = float(identity_matches / aligned_pair_count) if aligned_pair_count else 0.0
    coverage = float(aligned_pair_count / max(len(source), len(target))) if source or target else 1.0
    source_coverage = float(aligned_pair_count / len(source)) if source else 1.0
    target_coverage = float(aligned_pair_count / len(target)) if target else 1.0

    return AlignmentResult(
        score=score,
        aligned_source=aligned_source,
        aligned_target=aligned_target,
        source_to_target=source_to_target,
        target_to_source=target_to_source,
        local_identity=_local_identities(source, target, target_to_source, window),
        global_identity=global_identity,
        coverage=coverage,
        source_coverage=source_coverage,
        target_coverage=target_coverage,
        identity_matches=identity_matches,
        aligned_pair_count=aligned_pair_count,
        window=window,
    )


align = align_sequences

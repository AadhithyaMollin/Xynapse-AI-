from __future__ import annotations

import pytest

from xynapse.loop.v2.family.align import AlignmentInputError, align_sequences
from xynapse.physchem import BLOSUM62


def test_self_alignment_is_identity_diagonal() -> None:
    sequence = "ACDEFGHIK"
    result = align_sequences(sequence, sequence)
    expected = tuple(range(1, len(sequence) + 1))
    assert result.source_to_target == expected
    assert result.target_to_source == expected
    assert result.aligned_source == sequence
    assert result.aligned_target == sequence
    assert result.global_identity == 1.0
    assert result.coverage == 1.0
    assert result.local_identity == (1.0,) * len(sequence)


def test_affine_gap_maps_inserted_residues_and_scores_gap_open_once() -> None:
    source = "ACDEFGHIK"
    target = "ACDEWWFGHIK"
    result = align_sequences(source, target, gap_open=-20.0, gap_extend=-2.0)
    assert result.target_to_source[:4] == (1, 2, 3, 4)
    assert result.target_to_source[4:6] == (None, None)
    assert result.target_to_source[6:] == tuple(range(5, 10))
    expected_substitution_score = sum(float(BLOSUM62[aa, aa]) for aa in source)
    assert result.score == expected_substitution_score - 22.0
    assert result.aligned_source.count("-") == 2
    assert result.aligned_wt_pairs[4:6] == (("-", "W"), ("-", "W"))


def test_swapping_inputs_returns_inverse_maps_even_with_repeated_residues() -> None:
    source, target = "AAAAAC", "AAAAC"
    forward = align_sequences(source, target)
    reverse = align_sequences(target, source)
    assert forward.score == reverse.score
    assert forward.source_to_target == reverse.target_to_source
    assert forward.target_to_source == reverse.source_to_target
    assert forward.aligned_source == reverse.aligned_target
    assert forward.aligned_target == reverse.aligned_source


def test_planted_insertion_has_correct_offset_mapping() -> None:
    source = "ACDEFGHIK"
    target = "ACDEWFGHIK"
    result = align_sequences(source, target)
    assert result.target_to_source == (1, 2, 3, 4, None, 5, 6, 7, 8, 9)
    assert result.source_to_target == (1, 2, 3, 4, 6, 7, 8, 9, 10)
    assert result.target_coverage == 0.9
    assert result.source_coverage == 1.0


def test_local_identity_uses_target_windows_and_truncates_at_ends() -> None:
    result = align_sequences("ACDEFG", "ACAEFG", window=3)
    assert result.target_to_source == (1, 2, 3, 4, 5, 6)
    assert result.local_identity == pytest.approx((1.0, 2 / 3, 2 / 3, 2 / 3, 1.0, 1.0))
    assert result.global_identity == pytest.approx(5 / 6)


def test_shuffled_sequence_has_low_identity_and_deterministic_output() -> None:
    source, target = "ACDEFGHIKLMN", "NMLKIHGFEDCA"
    first = align_sequences(source, target)
    second = align_sequences(source, target)
    assert first == second
    assert first.global_identity < 0.25


def test_single_residue_alignment_and_input_validation() -> None:
    result = align_sequences("A", "A", window=1)
    assert result.target_to_source == (1,)
    assert result.global_identity == 1.0
    assert result.local_identity == (1.0,)
    with pytest.raises(AlignmentInputError, match="uppercase"):
        align_sequences("ac", "AC")
    with pytest.raises(AlignmentInputError, match="non-canonical"):
        align_sequences("AX", "AC")
    with pytest.raises(AlignmentInputError, match="gap_open"):
        align_sequences("AC", "AC", gap_open=-1.0, gap_extend=-2.0)
    with pytest.raises(AlignmentInputError, match="positive odd"):
        align_sequences("AC", "AC", window=2)


def test_biopython_pairwise_aligner_score_cross_check() -> None:
    try:
        from Bio.Align import PairwiseAligner
    except ImportError:
        pytest.skip("Biopython is unavailable; repository physchem matrix import is also unavailable")
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = BLOSUM62
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -1.0
    for source, target in (("ACDEFGHIK", "ACDEWFGHIK"), ("AAAAAC", "AAAAC")):
        ours = align_sequences(source, target)
        assert ours.score == pytest.approx(aligner.score(source, target))

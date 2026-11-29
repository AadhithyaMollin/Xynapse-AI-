from __future__ import annotations

import pytest

from xynapse.loop.schema import CANONICAL_AA, MutationKey, MutationParseError, format_mutation, parse_mutation


def test_round_trip_every_canonical_single_substitution() -> None:
    for wt in CANONICAL_AA:
        for mutant in CANONICAL_AA:
            if mutant == wt:
                continue
            token = f"{wt}1{mutant}"
            key = parse_mutation(token, protein_id="PTEST")
            assert key == MutationKey("PTEST", 1, wt, mutant)
            assert format_mutation(key) == token


def test_positions_are_one_based_and_boundary_positions_round_trip() -> None:
    first = parse_mutation("A1C", protein_id="PTEST")
    last = parse_mutation("A400C", protein_id="PTEST")
    assert (first.position, last.position) == (1, 400)
    assert format_mutation(first) == "A1C"
    assert format_mutation(last) == "A400C"


@pytest.mark.parametrize(
    ("token", "message"),
    [
        ("A0C", "positive 1-based integer"),
        ("A1A", "must differ"),
        ("B1A", "wt must be one canonical"),
        ("A1B", "mut must be one canonical"),
        ("A-1C", "invalid mutation"),
        ("A1*", "invalid mutation"),
        ("a1C", "invalid mutation"),
        (" A1C", "invalid mutation"),
        ("A1C ", "invalid mutation"),
        ("A1CG", "invalid mutation"),
        ("", "invalid mutation"),
    ],
)
def test_malformed_mutation_tokens_have_typed_errors(token: str, message: str) -> None:
    with pytest.raises(MutationParseError, match=message):
        parse_mutation(token)


def test_non_string_and_invalid_key_fields_are_rejected() -> None:
    with pytest.raises(MutationParseError, match="mutation must be a string"):
        parse_mutation(None)  # type: ignore[arg-type]
    with pytest.raises(MutationParseError, match="position must be a positive"):
        MutationKey("PTEST", 0, "A", "C")
    with pytest.raises(MutationParseError, match="protein_id must be a non-empty"):
        MutationKey("  ", 1, "A", "C")

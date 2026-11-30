"""Typed mutation keys and parsing errors for Lab Loop inputs."""
from __future__ import annotations

import re
from dataclasses import dataclass

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"
_MUTATION_RE = re.compile(r"([A-Z])([0-9]+)([A-Z])\Z", flags=re.ASCII)


class LoopInputError(ValueError):
    """Base class for invalid Lab Loop data."""


class MutationParseError(LoopInputError):
    """A mutation token is not a canonical single substitution."""


@dataclass(frozen=True)
class MutationKey:
    """Mutation key; protein_id may be absent for a standalone mutation token."""

    protein_id: str | None
    position: int
    wt: str
    mut: str

    def __post_init__(self) -> None:
        if self.protein_id is not None and (not isinstance(self.protein_id, str) or not self.protein_id.strip()):
            raise MutationParseError("protein_id must be a non-empty string when provided")
        if type(self.position) is not int or self.position < 1:
            raise MutationParseError(f"position must be a positive 1-based integer, got {self.position!r}")
        if not isinstance(self.wt, str) or len(self.wt) != 1 or self.wt not in CANONICAL_AA:
            raise MutationParseError(f"wt must be one canonical amino acid, got {self.wt!r}")
        if not isinstance(self.mut, str) or len(self.mut) != 1 or self.mut not in CANONICAL_AA:
            raise MutationParseError(f"mut must be one canonical amino acid, got {self.mut!r}")
        if self.wt == self.mut:
            raise MutationParseError(f"wild type and mutant residues must differ, got {self.wt!r}")

    @property
    def stable_key(self) -> tuple[str, int, str, str]:
        return (self.protein_id or "", self.position, self.wt, self.mut)


def parse_mutation(value: str, protein_id: str | None = None) -> MutationKey:
    """Parse a strict one-letter token such as ``R130G`` into a mutation key."""
    if not isinstance(value, str):
        raise MutationParseError(f"mutation must be a string like R130G, got {type(value).__name__}")
    match = _MUTATION_RE.fullmatch(value)
    if match is None:
        raise MutationParseError(f"invalid mutation {value!r}; expected one-letter WT + 1-based position + mutant")
    wt, position_text, mutant = match.groups()
    position = int(position_text)
    return MutationKey(protein_id=protein_id, position=position, wt=wt, mut=mutant)


def format_mutation(key: MutationKey) -> str:
    """Format the substitution portion of a validated mutation key."""
    if not isinstance(key, MutationKey):
        raise MutationParseError(f"expected MutationKey, got {type(key).__name__}")
    return f"{key.wt}{key.position}{key.mut}"

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import loop_claims_audit as claims_audit
from scripts import make_loop_report as report

ROOT = Path(__file__).resolve().parents[2]


def test_claims_audit_passes_committed_real_outputs() -> None:
    claims_audit.audit(ROOT)


def test_numeric_audit_rejects_hand_edited_number_in_temporary_readme(tmp_path: Path) -> None:
    aggregate, frozen, episodes, _ = report.load_inputs(ROOT)
    documents = report.render_documents(ROOT)
    readme_copy = tmp_path / "README.md"
    original = documents["README.md"]
    tampered = original.replace("2/0/0", "987654321.123/0/0", 1)
    assert tampered != original
    readme_copy.write_text(tampered, encoding="utf-8")

    readme_text = readme_copy.read_text(encoding="utf-8")
    readme_block = readme_text.split(report.README_BEGIN, 1)[1].split(report.README_END, 1)[0]
    with pytest.raises(claims_audit.ClaimsAuditError, match="numeric literal '987654321.123'"):
        claims_audit.audit_numeric_literals(
            (readme_block, documents["reports/loop/LOOP_REPORT.md"]),
            (aggregate, frozen, *episodes),
        )

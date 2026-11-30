from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


def test_existing_dashboard_keeps_its_five_tabs_and_disclaimer(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XYNAPSE_DATA_ROOT", str(tmp_path / "no-real-data"))
    app = AppTest.from_file(str(ROOT / "app/app.py")).run(timeout=30)

    assert not app.exception, [exception.value for exception in app.exception]
    assert len(app.tabs) == 5
    assert [tab.label for tab in app.tabs] == [
        "Overview", "Mutation explorer", "BIO-2 · PTEN", "BIO-1 · Evidence", "Reports & methods",
    ]
    assert any("Predictions are computational hypotheses" in element.value for element in app.warning)


def test_lab_loop_page_handles_absent_data_root(monkeypatch, tmp_path: Path) -> None:
    missing_root = tmp_path / "no-real-data"
    monkeypatch.setenv("XYNAPSE_DATA_ROOT", str(missing_root))
    app = AppTest.from_file(str(ROOT / "app/pages/2_lab_loop.py")).run(timeout=30)

    assert not app.exception, [exception.value for exception in app.exception]
    assert any(element.value == "Lab Loop" for element in app.header)
    assert any(str(missing_root) in element.value for element in app.error)

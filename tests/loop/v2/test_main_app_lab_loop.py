from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[3]


def test_main_dashboard_switches_to_lab_loop(monkeypatch, tmp_path: Path) -> None:
    missing_data_root = tmp_path / "no-real-data"
    monkeypatch.setenv("XYNAPSE_DATA_ROOT", str(missing_data_root))

    app = AppTest.from_file(str(ROOT / "app/app.py")).run(timeout=30)
    assert not app.exception, [exception.value for exception in app.exception]

    workspace = next(widget for widget in app.radio if widget.label == "Workspace")
    assert "Lab Loop" in workspace.options
    workspace.set_value("Lab Loop").run(timeout=30)

    assert not app.exception, [exception.value for exception in app.exception]
    assert any(element.value == "Lab Loop" for element in app.header)
    assert any(str(missing_data_root) in element.value for element in app.error)

    workspace = next(widget for widget in app.radio if widget.label == "Workspace")
    workspace.set_value("Prediction Workspace").run(timeout=30)
    assert not app.exception, [exception.value for exception in app.exception]
    assert len(app.tabs) == 5

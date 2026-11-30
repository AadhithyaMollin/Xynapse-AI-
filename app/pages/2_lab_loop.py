from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for import_root in (PROJECT_ROOT / "app", PROJECT_ROOT, PROJECT_ROOT / "src"):
    resolved_import_root = str(import_root)
    if resolved_import_root not in sys.path:
        sys.path.insert(0, resolved_import_root)

from loop_page import render_lab_loop

DISCLAIMER = "Predictions are computational hypotheses, not experimental findings."
st.set_page_config(page_title="Xynapse AI · Lab Loop", layout="wide")
render_lab_loop(st, PROJECT_ROOT, disclaimer=DISCLAIMER)

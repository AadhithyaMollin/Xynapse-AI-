# Lab Loop environment (Phase 0)

Measurements were run in this checkout; values describe this machine/session only.

- OS: macOS Darwin 27.2, arm64.
- Python: `python3.12` is Python 3.12.16 at `/opt/homebrew/opt/python@3.12/bin/python3.12`; system `python3` is Python 3.9.6 and there is no `python` command. A project-local `.venv` was created with Python 3.12.16 and installed from `requirements.txt` constrained by `requirements.lock`.
- Hardware: 10 logical CPUs; 16 GiB physical memory reported by `sysctl`; PyTorch 2.12.0 reports MPS available and CUDA unavailable.
- Installed versions in `.venv`: numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, scikit-learn 1.8.0, lightgbm 4.7.0, pyarrow 24.0.0, streamlit 1.57.0, matplotlib 3.10.9, pytest 9.2.0, torch 2.12.0. `streamlit.testing.v1.AppTest` imports successfully.
- Optional tools: `hypothesis`, `pytest-randomly`, `ruff`, and `mypy` are not installed. Property-style tests will use seeded parametrization; test-order checks will use reversed file order unless an existing project setup becomes available.
- HF cache: a snapshot for `facebook/esm2_t12_35M_UR50D` exists under `~/.cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/`; the snapshot includes `model.safetensors`. This is a user cache, not a repository artifact.
- Network: a HEAD request to the exact already-documented `https://proteingym.org/download` URL timed out at the 5-second request timeout. This does not establish that all network hosts are unreachable; no data download was attempted.
- Local research data: `data/` and `data/processed/` are absent. Tracked demo/release/report Parquet files exist, but they are not raw assay labels and are not admissible benchmark data.

Ignored command logs are under `logs/loop_phase0_*.log` and are not to be committed.

Predictions are computational hypotheses, not experimental findings.

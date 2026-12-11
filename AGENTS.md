# AGENTS.md — OpenBPMD Engineering & Contribution Guide

This file provides working conventions for AI coding agents and human contributors developing **OpenBPMD** (an open-source OpenMM implementation of Binding Pose Metadynamics, following Clark et al., *JCTC* 2016 and Lukauskis et al., *JCIM* 2022).

---

## 1. Repository Map

- `pyproject.toml` — Package metadata, console scripts (`openbpmd`, `openbpmd-analyze`), `pytest` markers, and `ruff` configuration.
- `openbpmd/` — Core Python package:
  - `simulation.py` — OpenMM minimization, restrained NVT equilibration, well-tempered metadynamics production, and PBC centering.
  - `analysis.py` — `PoseScore`, `ContactScore`, `CompScore`, per-replica scoring, and final-fifth pose aggregation.
  - `plotting.py` — Matplotlib plotting utilities (`single_rep_plot`, `plot_all_reps`) supporting headless rendering (`show=False`).
  - `workflow.py` — End-to-end `run_bpmd()` pipeline orchestration.
  - `cli.py` / `__main__.py` — Packaged `openbpmd` and `openbpmd-analyze` CLI entry points.
- `openbpmd/tests/` — Pytest suite (`test_openbpmd.py`) and reference fixtures (`files/`).
- `examples/` — Reference CDK2 (`1PXJ`/`1JVP`) inputs, example outputs (`stable_pose/`, `unstable_pose/`), and analysis scripts/notebooks.
- `conda-recipe/` — Conda packaging recipe.

---

## 2. Environment & Testing

- Conda environment: `openbpmd` (install editable with `pip install --no-deps --no-build-isolation -e .`).
- Run fast CPU unit tests from the repository root (no GPU required):
  ```bash
  pytest -v -m "not gpu"
  ```
- GPU integration tests (`@pytest.mark.gpu`: `test_minimize`, `test_equilibrate`, `test_produce`) require a CUDA-capable GPU and take seconds to ~30 minutes; never claim they passed unless they were actually executed on GPU.
- Every bug fix or new feature must come with tests (or updated tests) using `tmp_path` so tests never leave artifacts in the working tree or collide on shared directories.

---

## 3. Scientific & MD Simulation Guardrails

- **Do not silently alter protocol physics.** Keep the published BPMD defaults unless explicitly asked to change them (and document + test any change):
  - Minimization: PME (`1.0 nm` cutoff), `HBonds` constraints, `10 kJ/mol` tolerance.
  - Equilibration: 500 ps NVT at `300 K`, 2 fs Langevin (`1 ps^-1`), `5 kcal/mol/Å²` harmonic restraints on solute heavy atoms via massless dummy particles.
  - Production: well-tempered metadynamics at `300 K`, 4 fs HMR (`hydrogenMass = 4 amu`), bias factor `4.0`, hill height `0.3 kcal/mol`, `sigma = 0.002 nm`, deposition every 1 ps, `RMSDForce` over ligand heavy atoms + backbone anchor atoms within 5 Å (10 Å fallback) of protein COM, plus the zero-force `CustomCentroidBondForce` PBC workaround.
  - Scoring: `PoseScore` (backbone-aligned ligand heavy-atom RMSD), `ContactScore` (native heavy-atom contacts within `3.5 Å` normalized to the first tenth of the trajectory and capped at `1.0`), `CompScore = PoseScore - 5 * ContactScore`, aggregated over the **final fifth** of each trajectory.
- **Units at boundaries:** OpenMM uses `nm` / `kJ/mol` (`openmm.unit`), MDAnalysis uses `Å`, and MDTraj uses `nm`. Always state units explicitly in variable names, docstrings, and comments whenever converting or crossing library boundaries.
- **Platform default:** Keep `'CUDA'` as the default OpenMM platform for production simulations. If platform selection is exposed as an option, `'CUDA'` must remain the default.
- **No hardcoded dimensions:** Never hardcode trajectory frame counts (e.g. `99` / `100`) or replica counts (`10`). Derive array shapes from the data.
- **Canonical filenames:** Per-replica time-series scores are stored in `rep_<idx>/bpm_results.csv`; pose-level summary scores are stored in `results.csv`.

---

## 4. Production Python Standards

As OpenBPMD transitions from research scripts to a production Python package:

- **Packaging:** Use `pyproject.toml` with a proper `openbpmd` package layout and console script entry point (`openbpmd`). Avoid `sys.path.append(...)` hacks and wildcard imports (`from ... import *`) in library and CLI code.
- **Typing & Docstrings:** Add Python type annotations (`from __future__ import annotations`, `pathlib.Path`, `numpy.typing`) and NumPy-style docstrings to all public functions and classes.
- **API Hygiene:**
  - Prefer current library APIs (e.g. `openmm` before legacy `simtk.openmm`; MDAnalysis `results.rmsd` and `results.timeseries`).
  - Always use context managers (`with open(...) as f:`) for file I/O and `pathlib.Path` (or `os.path.normpath` / `os.path.join`) for path manipulation so trailing slashes and OS separators never break behavior.
  - Use the standard `logging` module in library code rather than bare `print()` statements; reserve stdout output for CLI entry points.
  - Raise specific built-in or custom exceptions (`ValueError`, `FileNotFoundError`) with actionable messages rather than bare `Exception`.
- **Modularity & Scope:** Keep simulation setup, MD execution, trajectory analysis, plotting, and CLI parsing cleanly separated. Keep changes focused on the requested task; avoid drive-by refactors of unrelated code.
- **Code Quality:** Follow PEP 8 (line length <= 88–100 chars, clean imports, no dead code). Run `ruff` (once configured) and `pytest` before committing.

---

## 5. Git & Commit SOPs

- **Commit messages:** Use a concise imperative subject line (<= 72 characters) and explain *why* in the body when the change is non-trivial.
- **Agent / Model Attribution Trailer (Required for AI-assisted commits):**
  Append a standard git trailer separated by a blank line at the end of every commit authored or materially assisted by an AI agent:
  ```text
  Assisted-by: <Harness> (<Model>)
  ```
  Examples:
  ```text
  Assisted-by: Antigravity (Gemini)
  Assisted-by: Claude Code (Claude Opus 4.6)
  Assisted-by: Codex (GPT-5)
  ```
  Use the actual harness and human-readable model name that performed the work.
- **Keep git clean:**
  - Never commit `__pycache__/`, `.pytest_cache/`, build outputs, or ad-hoc simulation outputs.
  - Do not modify or replace binary test/example fixtures (`.dcd`, `.prm7`, `.rst7`, `.npy`, `.pdb`) unless explicitly requested.
  - Never force-push or rewrite history on shared branches (`main`) unless explicitly instructed.

---

## 6. Agent Working Norms

1. **Read before editing:** Inspect the relevant source files, tests, and fixtures before proposing or making changes.
2. **Verify, don't assume:** Run the applicable tests after edits and report exact test outcomes—explicitly calling out anything skipped (such as CUDA tests on a CPU-only machine).
3. **Ask when ambiguous:** If a change affects scientific methodology, public CLI flags, or breaking file formats, confirm intent before proceeding.
4. **Preserve reproducibility:** Never weaken assertions or silently fall back to different physics/scoring behavior just to make a test pass.

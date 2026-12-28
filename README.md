# PC-1306 — Uniform-Resistivity MHD Validity & Reconnection Phase Diagram

Partial result for Physics Commons problem **PC-1306** (`PC-001306`):
> *"When does uniform-resistivity MHD describe the main phase of magnetic energy release?"*

## Contents

- [proof.md](proof.md) — Complete proofs, derivations, phase-diagram analysis, C++17 solver methodology, and primary-source audit.
- [log.md](log.md) — Chronological research log including Slurm job IDs and key catches.
- [solver/mhd2d.cpp](solver/mhd2d.cpp) — Zero-dependency C++17 deterministic 2D incompressible visco-resistive Hall-MHD pseudo-spectral solver (radix-2 2D FFT, 2/3 dealiasing, classical RK4, optional `--track-2d` spectral critical-point & induction-balance tracker).
- [verify.py](verify.py) / [verify.sh](verify.sh) — Reproducible verification suite (refuses `python3 -O` / `PYTHONOPTIMIZE`, verifies SHA-256 `manifest.json`, SymPy + 80-dps `python-flint` Arb + 60-dps `mpmath` + Chebyshev spectral collocation + live C++17 compile/replay + campaign GCI/scaling/2D induction balance + primary-source audit).
- [tamper_test.py](tamper_test.py) — 29 adversarial guard, manifest, symbolic math, solver sign-flip, local-sheet/Dreicer/temperature-ratio, 2D tracking, Ohmic `t=0` audit, plasmoid control, and data tamper tests.
- [data/](data/) — `certificates.json`, `phase_diagram_table.csv`, `mhd_linear_check.csv`, `mhd_campaign.csv`, `mhd_ohmic_audit.csv`, `mhd_plasmoid.csv`, `mhd_plasmoid_controls.csv`, `mhd_hall_2d_diag.csv`.
- [manifest.json](manifest.json), [summary.json](summary.json), [check_output.txt](check_output.txt) — Integrity manifest and canonical verifier output.
- [trace/events.jsonl](trace/events.jsonl) — Redacted `pc-trace/1` research trajectory.

## Replay

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
python3 -B tamper_test.py
```

Requires `python3` with `sympy`, `python-flint`, `mpmath`, `numpy`, `scipy`, and `g++` (C++17).
No copyrighted PDFs, `.tex` sources, or answer keys are redistributed in this repository.

## License

Text and data: CC BY 4.0. Code: Apache-2.0.

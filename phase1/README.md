# Phase 1 (frozen)

Code and the 810 run logs of the Phase-1 report: 3 datasets × 9 methods × 30 seeds, fixed budget of
100 fitness evaluations per run, heuristic repair operator, TPOT with the same number of evaluations.
Kept unchanged for reproducibility; the paper's Phase-2 results come from the code one folder up.

Run from inside this folder with the virtual environment one folder up, e.g.
`../.venv/bin/python gen.py` (tables and figures of the Phase-1 report into `out/`).
The datasets are read from `../openml_cache/`.

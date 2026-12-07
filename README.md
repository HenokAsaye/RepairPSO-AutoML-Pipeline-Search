# Repair-PSO for AutoML Pipeline Topology Search

Selected Topics in AI (ST-AI-2026), AAU SITE — Assignment 2, Topic #17

## Group 13 — member roster

| Member | Student ID |
|---|---|
| Abenezer Elias | UGR/3180/15 |
| Abel Guta | UGR/0165/15 |
| Bezawit Girma | UGR/6425/15 |
| Henok Asaye | UGR/4382/15 |
| Selamawit Kinetibeb | UGR/9049/15 |

## What this is

Repair-PSO is a particle swarm optimiser, written from scratch in NumPy, that searches the topology of a
machine-learning pipeline (a DAG of up to 8 preprocessing nodes followed by an estimator) together with all
hyperparameters. Every candidate is encoded as a vector in [0,1]^109. After every move, a repair operator clips
the genes to [0,1], reverses or removes edges that would create a cycle, and deactivates the most expensive
nodes until the pipeline fits the resource budget. Fitness is (1 − ROC-AUC) on 3 fixed cross-validation folds
plus λ·(number of nodes / K + time-out indicator).

No metaheuristic or optimisation library (DEAP, NiaPy, PySwarms, ...) is used. scikit-learn is used only to train
the operators of a decoded pipeline, never to drive the search.

## Files

| File | Purpose |
|---|---|
| `pipeline.py` | encoding Φ, repair operator R, fitness (Sections 3.1–3.2 of the paper) |
| `optimizers.py` | Repair-PSO and the baselines Random Search, TPE and GA, all from scratch |
| `tpot_baseline.py` | TPOT 1.1.0 (graph search space) run as an external baseline with the same folds, metric, time limit and budget |
| `data.py` | the three OpenML AutoML Benchmark datasets (blood-transfusion 1464, credit-g 31, vehicle 54), imputation and one-hot encoding, 70/30 split, fixed folds |
| `openml_cache/` | local copy of the three datasets, so no download is needed |
| `run.py` | 3 datasets × 9 methods × 30 seeds = 810 runs → `results.jsonl` (resumable) |
| `progress.py` | shows how many runs are finished per dataset and method |
| `gen.py` | Tables 2–3, figures (PDF + SVG) and statistics from `results.jsonl` → `out/` |
| `analyze.py` | optional quick summary in the terminal |
| `tests/test_core.py` | unit tests: the Section 3.4 walkthrough, feasibility after repair, random streams |
| `results.jsonl` | the 810 run logs behind every number in the paper |
| `run_log.txt`, `run_log_tpot.txt`, `gen_log.txt` | console logs of the runs and of `gen.py` (full statistics) |
| `out/` | generated tables, figures and `stats.json` used in the paper |
| `prisma/` | screening records of the PRISMA 2020 review (IEEE Xplore and Scopus-only records) |

Methods: `RS`, `TPE`, `GA`, `PSO` (Repair-PSO), the external baseline `TPOT`, and the ablation variants
`V1` (no inertia decay), `V2` (no boundary repair), `V3` (no acyclicity/budget repair), `V4` (no mutation).

## How to run

Python 3.10 to 3.13 (the paper used 3.12.16; `tpot==1.1.0` does not install on Python 3.14). On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python tests/test_core.py                                   # unit tests, a few seconds
.venv/bin/python run.py --jobs 8 --methods RS TPE GA PSO V1 V2 V3 V4  # 720 runs of the from-scratch methods
.venv/bin/python run.py --jobs 6 --methods TPOT                       # 90 TPOT runs (slow)
.venv/bin/python progress.py                                          # how many runs are done
.venv/bin/python gen.py                                               # tables, figures and statistics into out/
```

- `results.jsonl` already contains all 810 runs, so `gen.py` works without rerunning anything.
  To rerun from scratch, delete `results.jsonl` first; finished runs are otherwise skipped, so an
  interrupted run (e.g. after the computer goes to sleep) continues where it stopped.
- Run time: the 720 from-scratch runs take about 1.5 CPU hours (about 12 minutes with `--jobs 8`).
  The 90 TPOT runs take about 11 CPU hours (2–17 minutes each; about 2 hours with `--jobs 6`).
  One process of the from-scratch methods needs about 170 MB of RAM; TPOT processes need considerably more, so use fewer jobs on a small laptop.
- For timings comparable to the paper, limit each process to one thread:
  `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python run.py ...`
  (Windows PowerShell: `$env:OMP_NUM_THREADS=1` before the command).
- Every run uses its own random stream derived from (seed, dataset, method), so results are reproducible and
  methods never share random samples.

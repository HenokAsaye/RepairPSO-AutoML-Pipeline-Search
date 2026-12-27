# Repair-PSO: Constraint-Repairing Particle Swarm Optimisation for AutoML Pipeline Topology Search

Code, run logs and LaTeX sources for Repair-PSO. The repository holds two studies:

- **Journal version (`v3.0`, current):** the manuscript *Constraint-Repairing Particle Swarm Optimisation for AutoML
  Pipeline Topology Search under Equal Wall-Clock Budgets*: a confirmatory study on 21 OpenML-CC18 datasets against
  FLAML, AutoGluon-Tabular, SMAC3, TPOT, NiaAML, CMA-ES, DE and other optimisers, longer budgets, a constraint study
  and a scaling benchmark. See [Journal version](#journal-version-v30) below; the source is in `journal_paper/`.
- **Exploratory study (`v2.0`):** the 1950 runs on five datasets, first written up as Group 13's course paper for
  Selected Topics in AI (ST-AI-2026), AAU SITE (`Repair-PSO_paper.pdf`, source in `main.tex`, `sections/`).

Archived on Zenodo: [10.5281/zenodo.25490131](https://doi.org/10.5281/zenodo.25490131) (always the latest version).

## Authors and contribution matrix

| Member | Student ID | Systematic review and gap analysis (paper Section 2) | Code repository and experiments (paper Sections 3–4) |
|---|---|---|---|
| Abenezer Elias (team leader) | UGR/3180/15 | Database searches and search strings (Crossref, Scopus, IEEE Xplore) | Dataset loading and splits (`data.py`), experiment runner (`run.py`), progress tracking (`progress.py`), run log, OpenML metadata cache |
| Abel Guta | UGR/0165/15 | Title/abstract and full-text screening, eligibility criteria, PRISMA flow diagram | Repair-PSO and the Random Search, TPE and GA baselines (`optimizers.py`), SMAC3 and TPOT baselines (`sota_baselines.py`), anytime convergence figures, statistics log |
| Bezawit Girma | UGR/6425/15 | Summary of key studies, search budgets and topology constraints | Pipeline encoding, projection and fitness (`pipeline.py`), dependencies, run logs (`results.jsonl`, removed suspended runs), boxplot figures and statistics file |
| Henok Asaye | UGR/4382/15 | PRISMA screening records and counts, screening, included studies | Unit tests (`tests/`), quick analysis script (`analyze.py`), repository README, set-up and contribution file, results and ablation tables, PRISMA screening records, Phase-1 archive (`phase1/`) |
| Selamawit Kinetibeb | UGR/9049/15 | Thematic taxonomy, gap analysis matrix and synthesis of the research gap | Statistics, tables and figure generation (`gen.py`), pooled statistics (`paper_numbers.py`), critical-difference diagrams, local copy of the OpenML datasets |

## Method and exploratory study (v2.0)

Repair-PSO is a particle swarm optimiser, written from scratch in NumPy, that searches the topology of a
machine-learning pipeline (a DAG of up to 8 preprocessing nodes followed by an estimator) together with all
hyperparameters. Every candidate is encoded as a vector in [0,1]^109. Phase 2 adds three operators:

1. **Minimum-distortion orthogonal DAG projection** (`pipeline.project`): every moved particle is replaced by the
   nearest feasible point (squared Euclidean distance). The projection clips to the box and then switches off the
   cheapest set of nodes and edges so that the pipeline is acyclic and within the resource budget, exactly
   (branch and bound over node sets plus a minimum-weight feedback arc set by dynamic programming over subsets).
2. **Baldwinian velocity synchronisation**: after the projection, `v ← clip(x_new − x_old)`, so the momentum does
   not carry the particle back into the infeasible region (Lamarckian velocity drift).
3. **Successive-halving fidelity rungs**: each iteration scores all particles on 20 % of every fold's training
   data, the best half on 50 %, and the best quarter on 100 %; only full-fidelity results update the bests.

Fitness is (1 − ROC-AUC) on 3 fixed cross-validation folds plus λ·(number of nodes / K + time-out indicator).
Every method gets the **same wall-clock budget of 60 s per run**.

No metaheuristic or optimisation library (DEAP, NiaPy, PySwarms, ...) is used by Repair-PSO. scikit-learn is used
only to train the operators of a decoded pipeline, never to drive the search. SMAC3 and TPOT are used only as
external baselines.

## Files

| File | Purpose |
|---|---|
| `pipeline.py` | encoding Φ, projection P_Ω, Phase-1 repair (ablation), soft-penalty execution (ablation), multi-fidelity fitness with deadline (Sections 3.1–3.2 of the paper) |
| `optimizers.py` | Repair-PSO and its ablation variants, and the from-scratch baselines Random Search, TPE and GA, all under a wall-clock budget |
| `sota_baselines.py` | SMAC3 2.4.1 (random-forest Bayesian optimisation, the optimiser of Auto-sklearn) on the same encoding, and TPOT 1.1.0 (graph search space), both with the same wall-clock budget, folds and metric |
| `data.py` | the five OpenML-CC18 datasets (blood-transfusion 1464, credit-g 31, vehicle 54, diabetes 37, qsar-biodeg 1494), imputation and one-hot encoding, 70/30 split, fixed folds |
| `openml_cache/` | local copy of all 21 datasets (the five of the exploratory study and the 16 added in the journal version), so no download is needed |
| `run.py` | 5 datasets × 13 methods × 30 seeds = 1950 runs → `results.jsonl` (resumable) |
| `progress.py` | shows how many runs are finished per dataset and method |
| `analyze.py` | quick terminal summary of `results.jsonl`, also while the experiment is running |
| `gen.py` | all result tables, figures (PDF + SVG) and statistics of Section 4 from `results.jsonl`, plus the ablation of the basic swarm components from `phase1/results.jsonl` → `out/` |
| `paper_numbers.py` | the pooled numbers quoted in the text and abstract (pooled Wilcoxon tests, crossing times, evaluation counts, measured evaluation cost) → `paper_numbers.txt` |
| `tests/test_core.py` | unit tests: projection exact against brute force, feasibility, the Section 3.4 walkthrough, random streams |
| `results.jsonl` | the 1950 run logs of the main experiment |
| `suspended_runs_removed.jsonl` | 27 runs that were in progress while the laptop was suspended (they lost part of their wall-clock budget); removed and rerun with the same seeds, see Section 4.1 "Run integrity" |
| `run_log.txt`, `gen_log.txt` | console logs of the runs and of `gen.py` (full statistics) |
| `out/` | generated tables, figures and `stats.json` used in the paper |
| `prisma/` | screening records of the PRISMA 2020 review (IEEE Xplore and Scopus-only records) |
| `CONTRIBUTIONS.md` | member roster, contribution matrix and the files each member is responsible for |
| `phase1/` | frozen copy of the Phase-1 code and its 810 run logs (fixed budget of 100 evaluations); run its scripts from inside that folder |
| `main.tex`, `sections/`, `tables/`, `figures/`, `references.bib` | LaTeX source of the paper (Springer LNCS, pdfLaTeX) |
| `Repair-PSO_paper.pdf` | the compiled paper |
| `LICENSE`, `.zenodo.json` | MIT licence; metadata for the Zenodo archive |

Methods in `run.py`:

| Code | Method |
|---|---|
| `RPSO` | Repair-PSO (projection + velocity sync + successive halving) |
| `RS`, `TPE`, `GA` | from-scratch Random Search, TPE and genetic algorithm on the same encoding and projection |
| `SMAC` | SMAC3 hyperparameter-optimisation facade on the same encoding and projection |
| `TPOT` | TPOT 1.1.0, graph search space, its own operator space |
| `NOPROJ` | ablation A1: Phase-1 heuristic repair instead of the projection |
| `NOVS` | ablation A2: no velocity synchronisation |
| `NOSH` | ablation A3: no successive halving (every particle at full fidelity) |
| `P1` | Phase-1 Repair-PSO (heuristic repair, no velocity sync, no halving) under the same budget |
| `DP` | Death-Penalty PSO: infeasible candidates are discarded without training |
| `SP` | Soft-Penalty PSO: infeasible candidates are trained and penalised (μ = 0.1) |
| `DE` | ablation A4: + DE/current-to-pbest/1 donor for stagnant particles |

## How to run

Python 3.10 or newer (the paper used 3.12.16). On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python tests/test_core.py          # unit tests, about 10 seconds
.venv/bin/python run.py --jobs 6             # 1950 runs of 60 s each (about 5.6 hours with 6 parallel jobs)
.venv/bin/python progress.py                 # how many runs are done
.venv/bin/python analyze.py                  # quick look at the results so far
.venv/bin/python gen.py                      # tables, figures and statistics into out/
.venv/bin/python paper_numbers.py            # pooled numbers quoted in the text
```

- `results.jsonl` already contains all 1950 runs, so `gen.py` works without rerunning anything.
  To rerun from scratch, delete `results.jsonl` first; finished runs are otherwise skipped, so an interrupted
  experiment continues where it stopped.
- The budget is wall-clock time, so results depend on the machine. Use at most one job per **physical** core and
  keep the machine otherwise idle; `run.py` limits each process to one BLAS thread and shuffles the jobs so that
  every method sees the same load. A quick pilot: `python run.py --seeds 0 --W 20 --out pilot.jsonl`.
- TPOT and SMAC3 processes need more memory than the from-scratch methods (up to about 1 GB each).
- Every run uses its own random stream derived from (seed, dataset, method), so methods never share random samples.
- Do not let the machine sleep during the experiment: a suspension stops the process but not the wall clock.
  On Linux, run it under `systemd-inhibit --what=sleep:idle:handle-lid-switch`.
- A TPOT run that stops with "No individuals could be evaluated in the initial population" is repeated once with a
  fresh budget; if the repeat also fails, it is scored as having found no pipeline (f = 1). Any other error in a
  single run is logged and the run is skipped, so rerunning `run.py` retries it.

## Journal version (v3.0)

The journal manuscript *Constraint-Repairing Particle Swarm Optimisation for AutoML Pipeline Topology Search under
Equal Wall-Clock Budgets* extends the study above (now called the exploratory study) with a confirmatory study.
Its LaTeX source is in `journal_paper/` (Springer Nature template; `main.tex` is the paper, `supplementary.tex` the
Supplementary Information). Every table and figure in it is written by `gen_journal.py` from the logs in
`journal_results/`.

| File | Purpose |
|---|---|
| `run_journal.py` | the four studies of the journal version → `journal_results/<study>.jsonl` (resumable, shuffled): `main` (21 datasets × 15 methods × 4 seeds, 60 s), `w300` and `w900` (longer budgets), `cons` (constraint study: proposal budget and tight resource limit) |
| `ext_baselines.py` | FLAML, AutoGluon-Tabular and NiaAML, run in a separate environment (`requirements_ext.txt`) through a subprocess with the same splits |
| `sota_baselines.py` | adds SMAC3 on a native conditional space (`smac3_native`) and starts TPOT's Dask worker before the clock |
| `optimizers.py` | adds DE/rand/1/bin, CMA-ES and a budget in candidate proposals (`max_cands`) |
| `data.py` | 21 OpenML-CC18 datasets, encoded arrays cached in `openml_cache/encoded/`, optional repeated folds |
| `scaling.py` | run time of the exact projection and of the greedy fallback for K = 8 … 16 → `journal_results/scaling.json` |
| `gen_journal.py` | tables, figures and statistics (datasets as blocks) of the journal version → `journal_paper/tables`, `journal_paper/figures`, `journal_results/stats_journal.json` |
| `tests/test_journal.py` | unit tests for DE, CMA-ES, the proposal budget, repeated folds and the scaling benchmark |

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
python3.12 -m venv .venv_ext && .venv_ext/bin/pip install -r requirements_ext.txt   # FLAML, AutoGluon, NiaAML
.venv/bin/python tests/test_core.py && .venv/bin/python tests/test_journal.py
.venv/bin/python run_journal.py --study main --jobs 6   # then --study cons, w300 and w900 (about 9 hours in total on 6 cores)
.venv/bin/python scaling.py
.venv/bin/python gen_journal.py                    # works from the logs in journal_results/ without rerunning
```

## Licence

The code, run logs and generated results are released under the MIT licence (see `LICENSE`). The datasets in
`openml_cache/` are third-party data from OpenML, where all 21 are marked as public; please cite their original
sources. The copyright of the paper text remains with its authors.

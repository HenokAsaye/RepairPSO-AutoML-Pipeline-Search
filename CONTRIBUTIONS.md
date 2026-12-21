# Group 13: member roster and contribution matrix

Selected Topics in AI (ST-AI-2026), AAU SITE. Assignment 2, Topic #17, Phase 2 (revised full paper).
Repair-PSO for AutoML Pipeline Topology Search.

| Member | Student ID | Systematic review and gap analysis (paper Section 2) | Code and experiments (paper Sections 3–4) |
|---|---|---|---|
| Abenezer Elias (team leader) | UGR/3180/15 | Database searches and search strings (Crossref, Scopus, IEEE Xplore) | Dataset loading and splits for the five OpenML-CC18 datasets, experiment runner for the 1950 runs, progress tracking, run log, OpenML metadata cache |
| Abel Guta | UGR/0165/15 | Title/abstract and full-text screening, eligibility criteria, PRISMA flow diagram | Repair-PSO with velocity synchronisation, successive halving and the DE hybrid, the death- and soft-penalty variants, the Random Search, TPE and GA baselines, the SMAC3 and TPOT baselines, anytime convergence figures, statistics log |
| Bezawit Girma | UGR/6425/15 | Summary of key studies, search budgets and topology constraints | Pipeline encoding, exact minimum-distortion projection and multi-fidelity fitness, dependencies, the 1950 run logs and the removed suspended runs, boxplot figures, statistics file |
| Henok Asaye | UGR/4382/15 | PRISMA screening records and counts, screening, included studies | Unit tests, quick analysis script, README, repository set-up and this file, results and ablation tables, PRISMA screening records, Phase-1 archive |
| Selamawit Kinetibeb | UGR/9049/15 | Thematic taxonomy, gap analysis matrix and synthesis of the research gap | Statistics, tables and figure generation, pooled statistics for the text, critical-difference diagrams, local copy of the OpenML datasets |

## Files per member

| Member | Files |
|---|---|
| Abenezer Elias | `data.py`, `run.py`, `progress.py`, `run_log.txt`, `openml_cache/openml/openml.org/api/` (dataset metadata) |
| Abel Guta | `optimizers.py`, `sota_baselines.py`, `gen_log.txt`, `out/fig_anytime.*`, `out/fig_abl_*` |
| Bezawit Girma | `pipeline.py`, `requirements.txt`, `results.jsonl`, `suspended_runs_removed.jsonl`, `out/fig_box.*`, `out/stats.json` |
| Henok Asaye | `README.md`, `CONTRIBUTIONS.md`, `LICENSE`, `.zenodo.json`, `.gitignore`, `analyze.py`, `tests/test_core.py`, `out/table_*.tex`, `prisma/`, `phase1/` |
| Selamawit Kinetibeb | `gen.py`, `paper_numbers.py`, `paper_numbers.txt`, `out/fig_cd.*`, `openml_cache/openml/openml.org/data/` (dataset files) |

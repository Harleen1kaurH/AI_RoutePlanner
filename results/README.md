# `results/`: tables made by the scripts

The scripts write their result tables here. The tables themselves are **not in Git**: they are in the submitted zip, or made by the scripts in section 4 of the [main README](../README.md); this guide says what each one holds and which script makes it. The report's numbers come from these files.

Scores used below: **AUC** (how well a score ranks corners that later had a crime above quiet ones; 0.5 = random, 1 = perfect), **PR-AUC** (the same idea, focused on the rare crime corners), **PAI at 5%** (share of future crimes in the riskiest 5% of intersections ÷ 0.05; 1 = random). See the glossary in the main README for the other terms.

## Phase 1: data cleaning (`scripts/01_prepare_data.py`)

| File | One row per | What it holds |
|---|---|---|
| `cleaning_report.csv` | reason or note | For each data set: rows in, rows dropped (with the reason), rows out, and notes such as "night-time crimes against the person". Columns: dataset, kind (`rows_in` / `dropped` / `note` / `rows_out`), item, count |

## Phase 2: street graph (`scripts/02_build_graph.py`)

| File | One row per | What it holds |
|---|---|---|
| `phase2_report.csv` | reason or note | Same layout as the cleaning report: intersections merged, crimes and calls snapped or dropped (more than 30 m from an intersection), isolated / unlit / capped streets |
| `phase2_dropped_points.parquet` | dropped point | Every crime or call that couldn't be snapped, with its position and distance to the nearest intersection, for checking on a map |

## Phase 3: risk model (`scripts/03_train_model.py`)

| File | One row per | What it holds |
|---|---|---|
| `model_scores.csv` | model setting | Validation scores (Jul–Sep 2025) of the baseline (past 12-month count) and every model setting tried: train AUC, AUC, PR-AUC, PAI at 5%, the same on active corners, and a leakage flag |
| `single_feature_auc.csv` | feature | Validation AUC of each feature on its own; the best one sets the leakage limit |
| `health_checks.csv` | check | Leakage, shuffled labels and overfitting: value, limit, pass/fail |
| `ablation.csv` | feature group | Validation scores with one feature group removed, and the change in AUC |
| `calibration.csv` | risk group and split | Corners split into 10 groups by predicted chance: mean predicted vs share that really had a crime (validation; test rows added by `--final-test`) |
| `experiment_log.csv` | run | Every model run with its stage, settings, feature groups and scores, including the test runs |
| `test_scores.csv` | score | **Only with `--final-test`.** Test-period (Oct–Dec 2025) AUC, PR-AUC and PAI at 5% of the model, the baseline and their difference, each with a 95% range from 1,000 resamples |
| `decision_gate_check1.csv` | (one row) | **Only with `--final-test`.** Decision-gate check 1: are the model's AUC and PAI ranges entirely above the baseline's, and is it calibrated (ratio, slope)? `check1_passes` |

## Phase 5: weight tuning (`scripts/tune_weights.py`, `scripts/tune_presets.py`)

Both use 100 practice trips that are never used in Phase 6, and only past data.

| File | One row per | What it holds |
|---|---|---|
| `weight_tuning.csv` | weight combination and route | Routes 2 and 3 with every combination of crime / dark / isolated weights: share of trips within 25% of the shortest, median extra %, how much dark, isolated and past-crime exposure is avoided, and which combination was chosen |
| `preset_tuning.csv` | combination, route and user path | The same for the two user paths (Fewest past incidents, Best lit), with each path's own goal score and the chosen weights |

## Phase 6: route evaluation and the decision gate (`scripts/04_evaluate_routes.py`)

| File | One row per | What it holds |
|---|---|---|
| `route_results.csv` | trip and route | Routes 1–3 on 100 trips: length, % longer than the shortest, real test-period crimes within 50 m, % lit, isolated metres |
| `route_summary.csv` | route type | The averages of the above: **the main results table** |
| `astar_vs_dijkstra.csv` | trip and route | A\* cost vs Dijkstra cost; `match` must be True everywhere |
| `decision_gate_check2.csv` | (one row) | Check 2: crimes passed by Route 2 vs Route 3, their difference with a 95% range, trips where each did better, extra distance, `check2_passes` |
| `decision_gate.csv` | (one row) | The final decision: check 1, check 2, and which route is the main safer route |

## User paths (`scripts/compare_presets.py`, `scripts/diagnose_presets.py`)

| File | One row per | What it holds |
|---|---|---|
| `preset_results.csv` | trip and path | The shortest path and the two user paths (with counts and with ML) on the 100 Phase 6 trips: length, extra %, crimes within 50 m, % lit, isolated metres |
| `preset_summary.csv` | path | The averages of the above |
| `preset_decision.csv` | (one row) | The counts-vs-ML rule for "Fewest past incidents": crimes passed by each, the difference with a 95% range, and the source the rule picks |
| `preset_corner_check.csv` | trip and path | Test-period crimes at the intersections each path walks through: all of them (`check1_crimes`) and without the start and end (`check2_crimes`) |

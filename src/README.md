# `src/`: the project's code

Everything in here is one Python package, **`saferoutes`**. Each file is one phase of the project (plus `config.py` for the settings). The files only **define** functions; the scripts in `scripts/` and the demo in `app/` **call** them.

Any script, test or the app can use the code with:

```python
from saferoutes import config, data_pipeline, street_graph, risk_model, routing, tuning, evaluation
```

This works after the one-time `pip install -e .` from the project folder (see the main README).

---

## 1. How the files connect

Each file reads the files the previous one saved, and saves files for the next one. No file reaches back into an earlier file's internals; they only share **saved files** and the settings in `config.py`.

```
                        config.py  (settings + file names, read by every file)

 data/raw/  ──►  data_pipeline.py  ──►  street_graph.py  ──►  risk_model.py
 (downloads)      Phase 1: clean        Phase 2: map +        Phase 3: ML
                                         safety numbers        risk model
                                               │                     │
                                               ▼                     ▼
                                          routing.py  ◄──────────────┘
                                          Phase 5: A*, the three routes,
                                          the user paths, live incidents
                                               │
                          ┌────────────────────┼─────────────────────┐
                          ▼                    ▼                     ▼
                     tuning.py           evaluation.py        app/streamlit_app.py
                     Phase 5: pick       Phase 6: 100 test     Phase 7: demo map
                     the weights         trips + Phase 4 gate  (the user paths)
```

| Script | Calls | Phase |
|---|---|---|
| `scripts/00_download_osm.py` | `data_pipeline.make_study_area` + OSMnx | 1, step 1: study area, map, bars, areas (once, needs internet) |
| `scripts/01_prepare_data.py` | `data_pipeline.run()` | 1, step 2: clean and cut to the study area |
| `scripts/02_build_graph.py` | `street_graph.run()` | 2 |
| `scripts/03_train_model.py` | `risk_model.run()` | 3 (with `--final-test`: also the one-time test score, Phase 4 check 1) |
| `scripts/tune_weights.py` | `tuning.run()` | 5: pick the shared weights of Routes 2 and 3 |
| `scripts/tune_presets.py` | `tuning.run_presets()` | 5: pick the weights of the two user paths |
| `scripts/04_evaluate_routes.py` | functions in `evaluation` (which use `routing`) | 6 + Phase 4 check 2 and the decision gate |
| `scripts/compare_presets.py` | `evaluation.evaluate_presets`, `decide_crime_source` | 6: the user paths on the test trips, counts vs ML |
| `scripts/diagnose_presets.py` | `evaluation.sample_trips`, `routing` | 6: test-period crimes at the corners each user path walks through |
| `app/streamlit_app.py` | `routing.user_routes`, `describe_user_routes`, `add_incident` | 7 |

---

## 2. The files one by one

### `config.py`: shared settings

**What it does:** holds every setting in one place: file paths (with each file's columns), coordinate systems, night hours, cut-off dates, distances, model settings, routing weights, the study area. Contains no functions.

**Input:** nothing. **Output:** values like `config.NIGHT_HOURS` or `config.CRIME_CLEAN`, imported by every other file.

**Rule:** no other file types a setting or file path directly; they all use `config.NAME`, so a value changed here changes everywhere.

---

### `data_pipeline.py`: Phase 1, load and clean

**What it does:** builds the study area (the study-area box + 1 km margin, cut to the City of Ottawa boundary, so Gatineau is removed); then reads each raw download, keeps the columns we need, fixes formats (dates, hours, yes/no flags), converts every location to metres (EPSG:2951), drops bad rows **and rows outside the study area** while counting why, and saves clean tables. After Phase 1, every table covers exactly the same area as the map.

**Input** (`data/raw/`):

| Raw file | Required? |
|---|---|
| `study_area.parquet` (from `00_download_osm.py`) | Yes |
| `Criminal_Offences_Open_Data*.csv` (Ottawa Police) | Yes |
| `Street_Lights*.csv` (Open Ottawa) | Yes |
| `OC_Transpo_Stops*.csv` | Optional |
| `Calls_For_Service*.csv` (Ottawa Police) | Optional |
| `osm_venues.parquet` (from `00_download_osm.py --venues`) | Optional |

**Output** (`data/processed/` and `results/`):

| File | One row per | Main columns |
|---|---|---|
| `crime_clean.parquet` | crime | occurred_date, hour, offence_group, is_person, is_night, hour_unknown, geometry |
| `lights_clean.parquet` | light record | light_type, n_heads, wattage, geometry |
| `stops_clean.parquet` | bus stop | stop_code, stop_name, has_shelter, has_bench, geometry |
| `calls_clean.parquet` | call for service | received_date, hour, priority, initiated_by, is_night, is_urgent, geometry |
| `venues_clean.parquet` | bar / pub / nightclub | kind, name, opening_hours, geometry |
| `results/cleaning_report.csv` | drop reason or note | dataset, kind, item, count |

**Main functions:** `make_study_area` (used by `00_download_osm.py`) and `load_study_area`; for each dataset, a `load_raw_…` (read the file as downloaded) and a `clean_…(raw, study_area)` (returns the clean table **and** a `CleaningReport`; `study_area=None` keeps everything, which the tests use). `run()` loads the study area, then does all of them in order and saves the results. Helpers starting with `_` are for use inside this file only.

**Used by:** every later phase.

---

### `street_graph.py`: Phase 2, map and safety numbers

**What it does:** loads the OpenStreetMap walking network (already cut to the study area in Phase 1), converts it to metres, keeps the largest connected piece, attaches every crime and call to its nearest intersection, counts them per intersection per month, and puts safety numbers on every street. **No machine learning.**

**Input:** `data/raw/osm_walk_raw.graphml` (from `00_download_osm.py`), `crime_clean`, `lights_clean`, and optionally `calls_clean` (skipped with a warning if missing; then no `call_counts_monthly` is made and Phase 3 leaves out the calls features).

**Output** (`data/processed/`):

| File | Contents |
|---|---|
| `street_graph_eval.graphml`, `street_graph_demo.graphml` | Two copies, crimes before `TEST_CUTOFF` / `DEMO_CUTOFF` (only `past_crimes` and `crime_score` differ). Intersections (nodes with x, y) and streets (edges). Every street carries: length, lights_per_100m, longest_dark_gap_m, darkness, street_type, isolated, underpass, past_crimes, crime_score (past_crimes ÷ average over all streets, capped at `CRIME_SCORE_CAP`) |
| `crime_snapped.parquet` | `crime_clean` + `node_id` and `snap_distance_m` |
| `crime_counts_monthly.parquet` | node_id, month, n_person_night, n_all, n_property, n_mischief, n_theft |
| `call_counts_monthly.parquet` | node_id, month, n_calls_night_citizen, n_calls_night_urgent, n_calls_all |

**Main functions:** `load_osm_walk_graph` → `merge_close_intersections` (corners closer than 10 m become one) → `keep_largest_piece` → `snap_to_nodes` (crimes and calls) → `monthly_crime_counts`, `monthly_call_counts` → `add_light_features`, `add_street_type_features`, `add_crime_count_features` (uses `street_scores`, which also makes the ML score) → `save_graph`. `load_graph` reads the saved graph back for later phases.

**Map ID:** merging numbers the nodes 0, 1, 2, ..., so a node ID only means something for the map it came from. `street_graph.map_id(G)` hashes every node ID with its position; both graphs carry it as `G.graph["map_id"]`, and every file with a `node_id` column is saved with `save_node_table` (stamps the ID in the Parquet metadata) and read with `read_node_table` (raises if the ID differs). Phase 3 saves `training_table` and `node_risk_*` the same way.

**Drops:** everything Phase 2 receives is already inside the study area, so the only drop is "more than 30 m from an intersection" (put the count in the Phase 2 report).

**Important:** the crime numbers on streets count only crimes **before a cut-off date** (Oct 1, 2025 by default), so the evaluation never sees the crimes it's tested on.

**Used by:** `risk_model`, `routing`, `evaluation`, the app.

---

### `risk_model.py`: Phase 3, the ML model

**What it does:** for every intersection, predicts the chance of at least one night-time crime against the person in the next 3 months. It builds the training table (features from **before** each cut-off date, label from **after** it), trains and compares three models (simple count, logistic regression, gradient boosting), runs health checks, calibrates the probabilities, and saves a risk number for every intersection.

**Run:** `python scripts/03_train_model.py` (everything except the test score), then **once**, when the model is final, `python scripts/03_train_model.py --final-test`. A second `--final-test` refuses unless `--rerun-test` is given, and re-runs are logged.

**Input:** `street_graph_eval.graphml`, `crime_counts_monthly`, `lights_clean` (required); `call_counts_monthly`, `stops_clean`, `venues_clean` (optional: their features are left out if missing). Node-ID files are read with `street_graph.read_node_table` (map ID check).

**Output:**

| File | Contents |
|---|---|
| `data/processed/training_table.parquet` | node_id, cutoff, feature columns, label (0/1, missing at the demo cut-off), n_future |
| `data/processed/risk_model.joblib` | `{"eval": RiskModel, "demo": RiskModel}`: model + calibrator + feature list |
| `data/processed/node_risk_eval.parquet` | node_id, probability (calibrated), risk_score at the **test** cut-off (Oct 1, 2025), for the evaluation |
| `data/processed/node_risk_demo.parquet` | Same, at the **demo** cut-off (Jan 1, 2026) |
| `results/experiment_log.csv` | One row per run: stage, model, settings, feature groups, scores |
| `results/model_scores.csv` | Validation (and train) scores of the baseline and every setting tried |
| `results/ablation.csv` | Validation scores with one feature group removed |
| `results/single_feature_auc.csv` | Validation AUC of each feature on its own |
| `results/health_checks.csv` | Leakage, shuffled-label and overfitting checks, pass/fail |
| `results/calibration.csv` | Predicted vs observed by risk decile (validation; test rows added by `--final-test`) |
| `results/test_scores.csv`, `decision_gate_check1.csv` | Only with `--final-test`: test scores with 1,000-resample ranges, and Phase 4 check 1 |

**How it works:**
- **Rows:** every intersection in the graph at every cut-off (1st of each month, Jan 2022 to Oct 2025, plus the demo cut-off). Counts are stored once as an intersection × month grid of running totals, so each window is one subtraction.
- **Features** (`FEATURE_GROUPS`): crime history (1/3/12/36 months, and a count where a crime 6 months old counts half, `DECAY_HALF_LIFE_MONTHS`), other crimes, crimes at intersections within 250 m, lighting, street form (main roads, paths, how many intersections nearby), season (month of the cut-off), bus stops and bars, calls for service.
- **Split:** train = cut-offs up to Apr 1, 2025; validation = Jul 1, 2025; test = Oct 1, 2025. Settings (`LOGISTIC_C_GRID`, `BOOSTING_GRID`) are compared on validation AUC; the best ML model is kept.
- **Health checks** (`results/health_checks.csv`):
  - *Leakage:* the model is suspect if it removes more than 80% of the error left by the best single feature on its own (`LEAKAGE_ERROR_SHARE`, single-feature AUCs in `results/single_feature_auc.csv`). A fixed limit like 0.95 doesn't fit this data: one past count already reaches about 0.96.
  - *Shuffled labels:* the real model must beat every shuffled-label run (`SHUFFLED_SEEDS`) by `SHUFFLED_MIN_GAP`. With labels this rare the shuffled AUC lands well below 0.5 (the busiest corners, where the real cases are, get below-average scores by chance), so "≈ 0.5" is not the test.
  - *Overfitting:* train vs validation AUC. *Ablation* on a 1M-row sample.
  - Scores are also given on *active* corners (any past crime or call), because the many corners with no activity make the all-corner AUC look higher.
- **Calibration:** class weighting makes raw probabilities far too high, so a Platt step is fitted on the validation predictions of the model trained on train only. The eval model is then refitted on every row whose labels end before the test cut-off (train + validation), the demo model on every row whose labels end before the demo cut-off, and both reuse that calibrator. Platt keeps the order, so AUC and PAI don't change.
- **Decision gate check 1** (`--final-test`): the model's AUC and PAI@5% ranges must sit entirely above the baseline's, and calibration must pass (`CALIBRATION_RATIO_RANGE`, `CALIBRATION_SLOPE_RANGE`, fixed before the test).

**Used by:** `routing` (Route 3), `evaluation`, the app.

---

### `routing.py`: Phase 5, A*, the routes and the user paths

**What it does:** turns each street's numbers into a **cost** and uses A* to find the cheapest route. The three routes differ only in the cost:

| Route | `risk_source` | Cost of a street |
|---|---|---|
| 1. Shortest | `"none"` | length |
| 2. Safer, rules | `"counts"` | length × (1 + w_crime·crime_score + w_dark·darkness + w_isolated·isolated) |
| 3. Safer, ML | `"model"` | same, with `model_risk_score` instead of `crime_score` |

Both crime numbers are made by the same function, `street_graph.street_scores`: average of the street's two end intersections (past crimes for Route 2, ML probability for Route 3), divided by the average over **all** streets, with the same cap. So both have a city average of 1 and the same `w_crime` means the same thing; the comparison measures the risk source, not a scale difference.

**Input:** the graph from Phase 2, `node_risk_*.parquet` from Phase 3, a start and end intersection, and `Weights`.

**Output:** `Route` objects in memory (list of intersections, length, cost, number of intersections A* explored). Nothing is saved to disk.

**A\* and its heuristic:** `astar` is our own implementation (a priority queue on cost so far + estimated cost left). The estimate is the straight-line distance to the end, times `heuristic_factor(G)`: the smallest street length ÷ straight line in the graph (0.9972 here). Merging close corners in Phase 2 made some streets slightly shorter than the straight line between their new ends; the factor keeps the estimate from ever overestimating, so A\* always finds the cheapest route. `dijkstra_cost` checks this on every evaluation route.

**Main functions:**

| Group | Functions |
|---|---|
| Inputs | `attach_model_risk` (puts the ML risk on streets; run once after loading a graph), `nearest_node` (point → start/end intersection: a corner within 15 m, else the nearer end of the nearest street; error if > 200 m from every street) |
| Search | `edge_cost`, `straight_line_heuristic`, `heuristic_factor`, `astar` (cheapest of parallel streets, loop streets skipped), `dijkstra_cost` (correctness check) |
| Routes 1–3 (evaluation) | `shortest_route`, `safer_route_counts`, `safer_route_model`, `three_routes` (all use `config.DEFAULT_WEIGHTS`) |
| User paths (app) | `user_routes` → "shortest", "fewest_incidents", "best_lit", with the weights in `config.PRESET_WEIGHTS` and the crime source in `config.USER_CRIME_SOURCE` (ML; falls back to counts if the ML scores are missing); `preset_weights`, `preset_route`, `describe_user_routes` (label, stats and sentence per path) |
| Live incidents | `add_incident(G, node, count)`: raises past_crimes, crime_score and model_risk_score on the streets touching a corner by what `count` real incidents would add, so the next A\* run avoids it |
| Describing a route | `route_stats` (length, % lit, isolated metres, past-crime exposure), `compare_to_shortest` (one sentence, e.g. "25% more of the path length is lit (55% -> 80%) … for 12% more walking") |

**Checked by:** `tests/test_routing.py` (among others, A* must give the same cost as Dijkstra).

**Used by:** `evaluation`, the app.

---

### `tuning.py`: Phase 5, picking the weights

**What it does:** picks ONE set of weights (crime, dark, isolated) shared by Routes 2 and 3, by trying every combination in `config.TUNING_GRID` on 100 **practice** trips (seed `TUNING_SEED`, every Phase 6 trip removed). It measures only what the routes already know (length, lighting, isolation, past crimes), never the Oct–Dec 2025 crimes. A combination passes if both safer routes keep at least 90% of trips within 25% of the shortest; the passing one with the biggest average safety gain wins (ties: smaller weights).

**Input:** `street_graph_eval.graphml`, `node_risk_eval.parquet`. **Output:** `results/weight_tuning.csv`; the winner is copied into `config.DEFAULT_WEIGHTS`.

**User paths:** `run_presets` / `pick_preset` do the same for the two user paths (`scripts/tune_presets.py`), each with its own grid and goal (`config.PRESET_GRIDS`, `PRESET_GOALS`): *Fewest past incidents* avoids the most past crime, *Best lit* the most dark and isolated metres. They are tuned separately for counts and ML; the winners are in `config.PRESET_WEIGHTS`. Output: `results/preset_tuning.csv`.

**Main functions:** `weight_grid`, `practice_trips` (uses `evaluation.sample_trips`), `tuning_table`, `pick_weights`, `run`, `pick_preset`, `run_presets`.

---

### `evaluation.py`: Phase 6, testing the routes (and the Phase 4 decision gate)

**What it does:** picks 100 random trips (start and end 0.5–3 km apart), builds all three routes for each (using only data from before Oct 1, 2025), and measures each route against **real night crimes against the person from Oct–Dec 2025** that the system never saw. Also checks A\* against Dijkstra on every route, and makes the decision-gate checks.

**Measures per route:** length and % longer than the shortest, real crimes within 50 m (each counted once), % of length lit (≥ 3 lights per 100 m), isolated metres.

**Phase 4, the decision gate** (rule fixed before the test results were seen): Route 3 (ML) becomes the main safer route only if **check 1** (the model beats the simple count on the test period: `risk_model`, `--final-test`) **and check 2** pass. Check 2 (`gate_check2`): Route 3 passes fewer real crimes than Route 2 (paired bootstrap range entirely below 0) for about the same extra distance (within 2 percentage points). Otherwise Route 2 is the default. All three routes are always built and reported.

**User paths:** `evaluate_presets` measures the app's paths on the same trips; `decide_crime_source` applies the counts-vs-ML rule for "Fewest past incidents" (ties go to counts). The app's actual source is set in `config.USER_CRIME_SOURCE`.

**Input:** `street_graph_eval.graphml` with the ML risk attached (`node_risk_eval.parquet`), `crime_clean` (for the test-period crimes).

**Output:**

| File | Made by | Contents |
|---|---|---|
| `results/route_results.csv` | `04_evaluate_routes.py` | One row per (trip, route): length_m, extra_pct, crimes_passed, pct_lit, isolated_m |
| `results/route_summary.csv` | `04_evaluate_routes.py` | Averages per route type: the report's main results table |
| `results/astar_vs_dijkstra.csv` | `04_evaluate_routes.py` | A\* cost vs Dijkstra cost for every trip and route |
| `results/decision_gate_check2.csv`, `decision_gate.csv` | `04_evaluate_routes.py` | Check 2, and the final decision (reads check 1 from `decision_gate_check1.csv`) |
| `results/preset_results.csv`, `preset_summary.csv`, `preset_decision.csv` | `compare_presets.py` | The user paths per trip, their averages, and the counts-vs-ML rule applied |

**Main functions:** `sample_trips`, `crimes_in_test_period`, `route_line`, `route_measures`, `evaluate_trips`, `summarize`, `check_astar_matches_dijkstra`, `gate_check2`, `decision_gate`, `evaluate_presets`, `summarize_presets`, `decide_crime_source`.

---

## 3. Hand-off files at a glance

| File | Made by | Read by |
|---|---|---|
| `study_area.parquet` | `00_download_osm.py` (`data_pipeline.make_study_area`) | `data_pipeline.run()`, `00_download_osm.py --skip-graph` |
| `crime_clean.parquet` | `data_pipeline` | `street_graph`, `evaluation`, the app (intersection names for its labels) |
| `lights_clean.parquet` | `data_pipeline` | `street_graph`, `risk_model` |
| `stops_clean.parquet` | `data_pipeline` | `risk_model` |
| `calls_clean.parquet` | `data_pipeline` | `street_graph` |
| `venues_clean.parquet` | `data_pipeline` | `risk_model` |
| `street_graph_eval.graphml` | `street_graph` | `risk_model`, `routing`, `evaluation` |
| `street_graph_demo.graphml` | `street_graph` | `routing` (via the app) |
| `crime_snapped.parquet` | `street_graph` | `scripts/diagnose_presets.py` (each crime's intersection) |
| `crime_counts_monthly.parquet` | `street_graph` | `risk_model`, `street_graph` (crime numbers on streets) |
| `call_counts_monthly.parquet` | `street_graph` (only if `calls_clean` exists) | `risk_model` |
| `node_risk_eval.parquet` | `risk_model` | `routing` (via `evaluation`) |
| `node_risk_demo.parquet` | `risk_model` | `routing` (via the app) |

Files with a `node_id` column are stamped with the map ID: write them with `street_graph.save_node_table`, read them with `street_graph.read_node_table`. Exact column names and types are listed next to each path in `config.py`.

---

## 4. Code conventions

- **Type hints on every function**, for what goes in and what comes out (e.g. `-> tuple[gpd.GeoDataFrame, CleaningReport]`).
- **A docstring on every module, class and function**: what it does, and anything surprising.
- **Names starting with `_`** are helpers used only inside their own file.
- **Locations are always in metres (EPSG:2951)** once Phase 1 has run.
- **`table["intersection"]`, not `table.intersection`**: GeoPandas has a built-in method with that name.
- **Every setting comes from `config.py`**; no file types its own paths, dates or weights.
- **Tests** in `tests/` cover every rule that can be checked by hand on a few rows; they use small made-up maps and tables, so they need no data.

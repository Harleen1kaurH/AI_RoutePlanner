"""Shared settings for the whole project.

Every decision from the project plan lives here, so nobody hard-codes a
different value in their own file. Change a value here, not in your code.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
ROOT: Path = Path(__file__).resolve().parents[2]
DATA_RAW: Path = ROOT / "data" / "raw"
DATA_PROCESSED: Path = ROOT / "data" / "processed"
RESULTS: Path = ROOT / "results"

# ---------------------------------------------------------------------------
# Raw files (downloaded by hand, see data/README.md)
# ---------------------------------------------------------------------------
RAW_CRIME: Path = DATA_RAW / "Criminal_Offences_Open_Data.csv"
RAW_LIGHTS: Path = DATA_RAW / "Street_Lights.csv"
STUDY_AREA: Path = DATA_RAW / "study_area.parquet"         # made by scripts/00_download_osm.py
#   one row: name (str), area_km2 (float), geometry (Polygon/MultiPolygon, CRS_METRES)
RAW_OSM_GRAPH: Path = DATA_RAW / "osm_walk_raw.graphml"    # made by scripts/00_download_osm.py
RAW_OSM_AREAS: Path = DATA_RAW / "osm_areas.parquet"       # optional, same script
RAW_TRANSIT_STOPS: Path = DATA_RAW / "OC_Transpo_Stops.csv"
RAW_CALLS: Path = DATA_RAW / "Calls_For_Service.csv"       # download adds a number; any Calls_For_Service*.csv is found
RAW_OSM_VENUES: Path = DATA_RAW / "osm_venues.parquet"     # made by scripts/00_download_osm.py --venues
RAW_GTFS_DIR: Path = DATA_RAW / "gtfs"                    # optional, future: buses per hour at night

# ---------------------------------------------------------------------------
# Shared hand-off files (the "contracts" between team members)
# Column / attribute names are listed next to each file.
# ---------------------------------------------------------------------------
# Phase 1 -> everyone
CRIME_CLEAN: Path = DATA_PROCESSED / "crime_clean.parquet"
#   offence_id (int), occurred_date (datetime), reported_date (datetime),
#   hour (int 0-23), offence_summary (str), offence_category (str),
#   offence_group (str, see OFFENCE_GROUPS), is_person (bool), is_night (bool),
#   hour_unknown (bool), neighbourhood (str), intersection (str),
#   geometry (Point, CRS_METRES)
LIGHTS_CLEAN: Path = DATA_PROCESSED / "lights_clean.parquet"
#   light_id (int), light_type (str), n_heads (int), wattage (int),
#   geometry (Point, CRS_METRES)
STOPS_CLEAN: Path = DATA_PROCESSED / "stops_clean.parquet"
#   stop_id (int), stop_code (str or missing), stop_name (str),
#   has_shelter (bool), has_bench (bool), geometry (Point, CRS_METRES)
CALLS_CLEAN: Path = DATA_PROCESSED / "calls_clean.parquet"
#   call_id (int), received_date (datetime), hour (int 0-23), priority (int 1-7),
#   initiated_by ("citizen" / "officer"), is_night (bool), is_urgent (bool),
#   neighbourhood (str), intersection (str), geometry (Point, CRS_METRES)
VENUES_CLEAN: Path = DATA_PROCESSED / "venues_clean.parquet"
#   venue_id (str, e.g. "node/123"), kind ("bar", "pub", "nightclub", ...),
#   name (str or missing), opening_hours (str or missing),
#   geometry (Point, CRS_METRES)
CLEANING_REPORT: Path = RESULTS / "cleaning_report.csv"
#   one row per (dataset, item): rows in/out, rows dropped per reason, notes

# Phase 2 -> ML, routing, evaluation
# Every file below with a node_id column (and the Phase 3 files) is stamped with
# the street map's ID: save with street_graph.save_node_table, read with
# street_graph.read_node_table (refuses a file made from a different map).
CRIME_SNAPPED: Path = DATA_PROCESSED / "crime_snapped.parquet"
#   all CRIME_CLEAN columns + node_id (int), snap_distance_m (float)
CRIME_COUNTS_MONTHLY: Path = DATA_PROCESSED / "crime_counts_monthly.parquet"
#   node_id (int), month (datetime, first day of month),
#   n_person_night, n_all, n_property, n_mischief, n_theft (int)
CALL_COUNTS_MONTHLY: Path = DATA_PROCESSED / "call_counts_monthly.parquet"
#   node_id (int), month (datetime, first day of month),
#   n_calls_night_citizen, n_calls_night_urgent, n_calls_all (int)
#   only made if CALLS_CLEAN exists (calls are optional, like in Phase 1)
# Two copies of the street graph. Lights, isolation and street types are the
# same in both; only past_crimes and crime_score differ (crimes before the cut-off).
STREET_GRAPH_EVAL: Path = DATA_PROCESSED / "street_graph_eval.graphml"   # cut-off = TEST_CUTOFF, for Phase 6
STREET_GRAPH_DEMO: Path = DATA_PROCESSED / "street_graph_demo.graphml"   # cut-off = DEMO_CUTOFF, for the demo
#   edge attributes: see EDGE_ATTRIBUTES below; graph attribute map_id (str)

# Phase 3 -> routing, evaluation, demo
TRAINING_TABLE: Path = DATA_PROCESSED / "training_table.parquet"
#   node_id (int), cutoff (datetime), <risk_model.FEATURE_GROUPS columns, float32>,
#   label (float: 1/0, missing where the 3 label months go past DATA_END, e.g. DEMO_CUTOFF),
#   n_future (float, same)
NODE_RISK_EVAL: Path = DATA_PROCESSED / "node_risk_eval.parquet"   # cut-off = TEST_CUTOFF
NODE_RISK_DEMO: Path = DATA_PROCESSED / "node_risk_demo.parquet"   # cut-off = DEMO_CUTOFF
#   node_id (int), probability (float 0-1, calibrated), risk_score (float, 1 = city average)
MODEL_FILE: Path = DATA_PROCESSED / "risk_model.joblib"
#   {"eval": RiskModel, "demo": RiskModel}: see risk_model.RiskModel

WEIGHT_TUNING: Path = RESULTS / "weight_tuning.csv"   # one row per weight combination tried (Phase 5)
PRESET_TUNING: Path = RESULTS / "preset_tuning.csv"   # one row per (preset, crime source, combination) tried

# Phase 3 results (for the report)
EXPERIMENT_LOG: Path = RESULTS / "experiment_log.csv"          # one row per model run
MODEL_SCORES: Path = RESULTS / "model_scores.csv"              # validation scores of every model tried
ABLATION_RESULTS: Path = RESULTS / "ablation.csv"              # validation scores with one feature group removed
SINGLE_FEATURE_AUC: Path = RESULTS / "single_feature_auc.csv"  # validation AUC of each feature on its own
HEALTH_CHECKS: Path = RESULTS / "health_checks.csv"            # leakage and shuffled-label checks, pass/fail
CALIBRATION_TABLE: Path = RESULTS / "calibration.csv"          # predicted vs observed, by risk decile
TEST_SCORES: Path = RESULTS / "test_scores.csv"                # final test (made only with --final-test)
DECISION_GATE_CHECK1: Path = RESULTS / "decision_gate_check1.csv"   # Phase 4, check 1 (with --final-test)

# Phase 6 results (scripts/04_evaluate_routes.py)
ROUTE_RESULTS: Path = RESULTS / "route_results.csv"        # one row per (trip, route)
ROUTE_SUMMARY: Path = RESULTS / "route_summary.csv"        # averages per route: the report's results table
ASTAR_VS_DIJKSTRA: Path = RESULTS / "astar_vs_dijkstra.csv"
DECISION_GATE_CHECK2: Path = RESULTS / "decision_gate_check2.csv"   # Phase 4, check 2
DECISION_GATE: Path = RESULTS / "decision_gate.csv"                 # Phase 4, final decision (checks 1 + 2)

# Edge attributes every street in STREET_GRAPH_EVAL / STREET_GRAPH_DEMO must carry
EDGE_ATTRIBUTES: tuple[str, ...] = (
    "length",            # metres (from OSMnx)
    "lights_per_100m",   # float
    "longest_dark_gap_m",
    "darkness",          # float 0-1, 1 = no lights
    "street_type",       # OSM highway tag, e.g. "primary", "footway"
    "isolated",          # 0/1: park path, alley, parking lot, industrial
    "underpass",         # 0/1: tunnel or covered
    "past_crimes",       # avg of the two end intersections, crimes since CRIME_HISTORY_START (fallback crime number)
    "crime_score",       # past_crimes / avg over ALL streets, capped at CRIME_SCORE_CAP (Route 2)
    "model_risk_score",  # ML probability, avg of two ends / avg over ALL streets, same cap (Route 3)
    # Both are made by street_graph.street_scores, so they are on the same scale.
)

# ---------------------------------------------------------------------------
# Coordinate systems
# ---------------------------------------------------------------------------
CRS_METRES: str = "EPSG:2951"   # MTM zone 9 (metres). Everything is converted to this.
CRS_CRIME_RAW: str = "EPSG:2951"
CRS_LIGHTS_RAW: str = "EPSG:3857"  # Web Mercator
CRS_STOPS_RAW: str = "EPSG:4326"   # bus stops: Latitude / Longitude columns
CRS_CALLS_RAW: str = "EPSG:3857"   # calls for service: x / y in Web Mercator (like the lights)
CRS_LATLON: str = "EPSG:4326"

# ---------------------------------------------------------------------------
# Study area
# ---------------------------------------------------------------------------
DEMO_AREA: tuple[str, ...] = ("Centretown", "Byward Market", "Lowertown")

# Team's study area (Phase 2 design doc, Decision 1): a box from Stittsville (west)
# to Orleans (east), Manotic (south) to the Ottawa River (north); Findlay Creek is
# inside. (west, south, east, north) in longitude/latitude. Check it on
# bboxfinder.com before downloading.
#
# scripts/00_download_osm.py turns it into the study area (STUDY_AREA file):
#   1. widen the box by STUDY_MARGIN_M on every side, so roads that run close
#      to the edge are not cut into islands
#   2. keep only the part inside the official City of Ottawa boundary
#      (CITY_PLACE_NAME), which removes Gatineau exactly along the border
# The map, bars and areas are downloaded inside it, and Phase 1 drops every
# crime, light, stop and call outside it. Change these, then re-run
# 00_download_osm.py and 01_prepare_data.py.
STUDY_BBOX_LATLON: tuple[float, float, float, float] = (-75.97, 45.20, -75.44, 45.52)
STUDY_MARGIN_M: float = 1_000.0
CITY_PLACE_NAME: str = "City of Ottawa, Ontario, Canada"

# Extra street tags to keep (OSMnx keeps highway, tunnel, bridge, service, ... by default)
OSM_EXTRA_WAY_TAGS: tuple[str, ...] = ("covered", "footway", "lit")

# Area shapes for the optional isolation check (water, parks, parking, industrial)
OSM_AREA_TAGS: dict[str, bool | str | list[str]] = {
    "waterway": True,
    "natural": "water",
    "leisure": "park",
    "amenity": "parking",
    "landuse": "industrial",
}

# Bars and pubs (scripts/00_download_osm.py --venues)
OSM_VENUE_TAGS: dict[str, bool | str | list[str]] = {
    "amenity": ["bar", "pub", "nightclub", "biergarten"],
}

# Box around the whole City of Ottawa in CRS_METRES: (min_x, min_y, max_x, max_y).
# Points outside it are location errors (e.g. a light near the equator) and are
# dropped first; points inside it but outside the study area are dropped next,
# under a separate reason.
OTTAWA_BOUNDS_M: tuple[float, float, float, float] = (315_000.0, 4_979_000.0, 404_000.0, 5_046_000.0)

# ---------------------------------------------------------------------------
# Crime definitions
# ---------------------------------------------------------------------------
# The police file covers crimes REPORTED in 2018-2025. Some occurred much
# earlier (back to 1948); those are dropped because years before 2018 are
# incomplete.
DATA_START: date = date(2018, 1, 1)
DATA_END: date = date(2025, 12, 31)

PERSON_CRIME_PREFIX: str = "Crimes Against The Person"
NIGHT_HOURS: frozenset[int] = frozenset({18, 19, 20, 21, 22, 23, 1, 2, 3, 4, 5})
UNKNOWN_HOUR: int = 0   # hour 0 looks like "time unknown"; never counted as night

# Calls for service: hour 0 is REAL midnight here (counts fall smoothly
# 11 pm -> midnight -> 1 am), unlike the crime file, so it counts as night.
CALLS_NIGHT_HOURS: frozenset[int] = NIGHT_HOURS | {0}
URGENT_PRIORITY_MAX: int = 2    # priority 1-2 = most urgent calls

# Offence Category -> our group. Used for the activity features in Phase 3.
# Anything not listed becomes "other".
OFFENCE_GROUPS: dict[str, str] = {
    # crimes against the person
    "Assaults": "person",
    "Attempting The Commission Of A Capital Crime": "person",
    "Commodification Of Sexual Activity": "person",
    "Other Violations Involving Violence Or The Threat Of Violence": "person",
    "Sexual Violations": "person",
    "Violations Causing Death": "person",
    "Violations Resulting In The Deprivation Of Freedom": "person",
    # property
    "Theft $5000 and Under": "theft",
    "Theft Over $5000": "theft",
    "Theft - Motor Vehicle": "theft",
    "Possession / Trafficking Stolen Goods": "theft",
    "Mischief": "mischief",
    "Arson": "mischief",
    "Break and Enter": "break_and_enter",
    "Fraud": "fraud",          # often recorded at a home or police station, not on the street
}

# ---------------------------------------------------------------------------
# Distances (metres)
# ---------------------------------------------------------------------------
SNAP_MAX_DISTANCE_M: float = 30.0      # crime -> nearest intersection
LIGHT_BUFFER_M: float = 25.0           # lights counted for a street
LIGHTS_NEAR_NODE_M: float = 50.0       # lights counted for an intersection
STOPS_NEAR_NODE_M: float = 200.0       # bus stops counted for an intersection
VENUES_NEAR_NODE_M: float = 100.0      # bars and pubs counted for an intersection
NEIGHBOUR_RADIUS_M: float = 250.0      # neighbouring intersections
DARK_THRESHOLD_LIGHTS_PER_100M: float = 3.0   # >= this means darkness = 0

# About 6,000 light records share a position with another record: two lights
# on one pole, exact copies, or an old light that was replaced but never
# removed. lights_clean keeps every record; Phase 2 counts each position ONCE
# (positions rounded to this precision) for lights_per_100m and dark gaps.
LIGHT_POSITION_ROUND_M: float = 0.1
CRIME_NEAR_ROUTE_M: float = 50.0       # evaluation: crimes "passed" by a route

# ---------------------------------------------------------------------------
# Street graph (Phase 2)
# ---------------------------------------------------------------------------
MERGE_DISTANCE_M: float = 10.0   # merge intersections closer than this
PHASE2_REPORT: Path = RESULTS / "phase2_report.csv"               # like CLEANING_REPORT
PHASE2_DROPPED: Path = RESULTS / "phase2_dropped_points.parquet"  # every dropped crime/call + reason

# offence_group values (OFFENCE_GROUPS) that count as crimes against property
PROPERTY_GROUPS: tuple[str, ...] = ("theft", "mischief", "break_and_enter")

# Lighting: streets shorter than this are treated as this long when computing lights per 100 m
MIN_LIGHT_LENGTH_M: float = 10.0

# Crime numbers on streets count crimes from this date up to the cut-off
CRIME_HISTORY_START: date = date(2022, 1, 1)
# Highest crime_score AND model_risk_score a street can get (same cap for both).
# Scores are street value / average over all streets, so most streets are 0
# and streets with crime are well above 1 (one past crime ~6, a typical crime
# street ~12). 25 = about the 99th percentile on the study-area map (Nov 2026
# check: 99th percentile 22.4), so about 1% of streets reach it and only the
# extreme hot spots are trimmed. Re-check with the Phase 2 report line
# "street segments at the crime_score cap" if the map or crime window changes.
CRIME_SCORE_CAP: float = 25.0

# Number types of the attributes Phase 2 adds, so load_graph can turn them
# back from text into numbers (as GraphML stores everything as text).
EDGE_NUMBER_TYPES: dict[str, type] = {
    "lights_per_100m": float,
    "longest_dark_gap_m": float,
    "darkness": float,
    "isolated": int,
    "underpass": int,
    "past_crimes": float,
    "crime_score": float,
    "model_risk_score": float,   # added later by routing.attach_model_risk
}
GRAPH_NUMBER_TYPES: dict[str, type] = {"crime_score_average": float, "model_risk_average": float}

# Street-type rules for add_street_type_features
ISOLATED_HIGHWAYS: set[str] = {"path", "track", "steps"}
STREET_SIDE_FOOTWAYS: set[str] = {"sidewalk", "crossing"}      # footways that are NOT isolated
ISOLATED_SERVICES: set[str] = {"alley", "parking_aisle", "driveway"}
UNDERPASS_TUNNEL_TAGS: set[str] = {"yes", "building_passage"}  # not "culvert"
# Most important first; used to pick one street_type when a street has several
STREET_TYPE_ORDER: tuple[str, ...] = (
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
    "unclassified", "residential", "living_street", "pedestrian", "service",
    "footway", "cycleway", "bridleway", "path", "steps", "track",
)

# ---------------------------------------------------------------------------
# Time split (Phase 3)
# ---------------------------------------------------------------------------
LABEL_MONTHS: int = 3
TRAIN_FIRST_CUTOFF: date = date(2022, 1, 1)
TRAIN_LAST_CUTOFF: date = date(2025, 4, 1)   # labels end Jun 30, 2025
VALIDATION_CUTOFF: date = date(2025, 7, 1)   # labels Jul-Sep 2025
TEST_CUTOFF: date = date(2025, 10, 1)        # labels Oct-Dec 2025, used ONCE
DEMO_CUTOFF: date = date(2026, 1, 1)         # "current" risk for the demo

# Features (Phase 3)
DECAY_HALF_LIFE_MONTHS: float = 6.0   # pn_decayed: a crime 6 months old counts half
# street_type values that count as a main road for n_main_roads
MAIN_ROAD_TYPES: frozenset[str] = frozenset({
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
})

# Model choice (Phase 3). Settings tried on VALIDATION; the best by AUC is kept.
LOGISTIC_C_GRID: tuple[float, ...] = (0.1, 1.0)
BOOSTING_GRID: tuple[dict[str, float | int], ...] = (
    {"learning_rate": 0.1, "max_leaf_nodes": 15, "min_samples_leaf": 1000, "l2_regularization": 1.0, "max_iter": 200},
    {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 500, "l2_regularization": 1.0, "max_iter": 400},
    {"learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 200, "l2_regularization": 0.0, "max_iter": 400},
)

# Health checks (Phase 3)
# Leakage: a fixed AUC limit (e.g. 0.95) doesn't fit this data. Night crime is so
# concentrated that ONE past count (all_12m) already reaches ~0.96 on its own.
# Instead, compare with the best single feature: a model is suspect if it removes
# more than (1 - LEAKAGE_ERROR_SHARE) of the error the best single feature leaves,
#   suspect  if  (1 - model AUC) < LEAKAGE_ERROR_SHARE * (1 - best single-feature AUC)
# e.g. best single 0.956 -> suspect above 0.991. Leaked future crimes push AUC to ~1.
LEAKAGE_ERROR_SHARE: float = 0.2
# Shuffled labels: with labels this rare (<1 % of rows), a model trained on shuffled
# labels does NOT land at AUC 0.5 (it lands well below; see the Phase 3 notes), so the
# check is: the real model's validation AUC must beat EVERY shuffled run by this much.
SHUFFLED_SEEDS: tuple[int, ...] = (1, 2, 3)
SHUFFLED_MIN_GAP: float = 0.2
HEALTH_CHECK_MAX_ROWS: int = 1_000_000   # shuffled-label and ablation runs use a random sample this big
BOOTSTRAP_RESAMPLES: int = 1_000

# Calibration check (Phase 4, check 1). Fixed BEFORE looking at the test set.
#   ratio = mean predicted probability / observed share of label 1
#   slope = slope of a logistic fit of label on logit(predicted); 1 = perfect
CALIBRATION_RATIO_RANGE: tuple[float, float] = (0.8, 1.25)
CALIBRATION_SLOPE_RANGE: tuple[float, float] = (0.8, 1.2)
# Which graph file holds the crime numbers for which cut-off (Phase 2 saves both).
# Matches NODE_RISK_EVAL / NODE_RISK_DEMO, so Routes 2 and 3 always use the same dates.
STREET_GRAPHS: dict[date, Path] = {
    TEST_CUTOFF: STREET_GRAPH_EVAL,
    DEMO_CUTOFF: STREET_GRAPH_DEMO,
}
# ---------------------------------------------------------------------------
# Routing (Phase 5)
# ---------------------------------------------------------------------------
# Shared weights for Routes 2 and 3, picked by scripts/tune_weights.py on 100
# practice trips (seed TUNING_SEED, no Phase 6 trips, no Oct-Dec 2025 crimes):
# the strongest combination where BOTH safer routes keep >= 90% of trips within
# MAX_DETOUR_RATIO (here 91% and 90%, median about 7% longer than the shortest).
# Fixed before Phase 6; results/weight_tuning.csv has every combination tried.
# If the Phase 2 lighting/isolation numbers change, re-run the tuning.
DEFAULT_WEIGHTS: dict[str, float] = {"crime": 0.3, "dark": 1.0, "isolated": 2.0}
MAX_DETOUR_RATIO: float = 1.25   # target when tuning weights

# Weight tuning (scripts/tune_weights.py, saferoutes.tuning). Fixed BEFORE Phase 6.
# One shared set of weights for Routes 2 and 3, picked on PRACTICE trips (a
# different seed from Phase 6, overlap removed) using only what the routes
# already know: length, lighting, isolation and past crimes. Real Oct-Dec 2025
# crimes are never used here; they are kept for Phase 6.
TUNING_SEED: int = 7                       # practice trips (Phase 6 uses RANDOM_SEED)
TUNING_N_TRIPS: int = 100
TUNING_GRID: dict[str, tuple[float, ...]] = {
    "crime": (0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3),
    "dark": (0.25, 0.5, 1.0, 2.0),
    "isolated": (0.25, 0.5, 1.0, 2.0),
}
# (The first grid stopped at 0.1 / 1.0 / 1.0 and its winner was that top
# corner, still inside the detour limit, so the grid was widened upward.)
TUNING_MIN_SHARE_WITHIN_DETOUR: float = 0.9   # both routes: >= 90% of trips within MAX_DETOUR_RATIO

# Three paths for users (routing.user_routes): shortest, fewest past incidents,
# best lit. Each preset's weights are picked by scripts/tune_presets.py on the
# same practice trips (TUNING_SEED), once with each crime source ("counts" =
# crime_score, "model" = model_risk_score), then frozen in PRESET_WEIGHTS.
#   fewest_incidents: crime only; pick the crime weight that avoids the most
#                     PAST crimes (past_crime_cut)
#   best_lit:         light + isolation, a little crime (at least 0.05, so it
#                     always avoids some past crime); pick the biggest average
#                     of dark_cut and isolated_cut
# Both: the route must keep >= TUNING_MIN_SHARE_WITHIN_DETOUR of trips within
# MAX_DETOUR_RATIO. Ties go to the smaller weights.
PRESET_GRIDS: dict[str, dict[str, tuple[float, ...]]] = {
    "fewest_incidents": {"crime": (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0),
                         "dark": (0.0,), "isolated": (0.0,)},
    "best_lit": {"crime": (0.05, 0.1),      # never 0: best lit stays "kinda safe" too
                 "dark": (0.5, 1.0, 2.0, 3.0), "isolated": (0.5, 1.0, 2.0, 3.0)},
}
PRESET_GOALS: dict[str, tuple[str, ...]] = {          # which cuts each preset maximises
    "fewest_incidents": ("past_crime_cut",),
    "best_lit": ("dark_cut", "isolated_cut"),
}

# Chosen by scripts/tune_presets.py (practice trips only; results/preset_tuning.csv).
# FROZEN before the comparison on the Phase 6 trips: do not change after it.
#   (preset, crime source) -> {"crime", "dark", "isolated"}
# Practice-trip numbers (share of trips within 25%, median extra, cuts vs shortest):
#   fewest_incidents/counts: 90%, +3.0%, past crimes -95%
#   fewest_incidents/model:  96%, +3.4%, past crimes -85% (ML risk is spread over
#                            more streets, so a weaker weight already steers hard)
#   best_lit/counts:         91%, +4.3%, unlit -43%, isolated -80%, past crimes -59%
#   best_lit/model:          91%, +4.3%, unlit -46%, isolated -74%, past crimes -54%
PRESET_WEIGHTS: dict[tuple[str, str], dict[str, float]] = {
    ("fewest_incidents", "counts"): {"crime": 1.0, "dark": 0.0, "isolated": 0.0},
    ("fewest_incidents", "model"): {"crime": 0.5, "dark": 0.0, "isolated": 0.0},
    ("best_lit", "counts"): {"crime": 0.05, "dark": 2.0, "isolated": 2.0},
    ("best_lit", "model"): {"crime": 0.05, "dark": 3.0, "isolated": 1.0},
}

# Which crime source the user paths use (decided by the team after
# scripts/compare_presets.py; both presets use the same source).
# Rule, fixed BEFORE the comparison is run, on the Phase 6 trips (seed
# RANDOM_SEED) with the real test-period crimes, for "fewest_incidents":
#   1. crimes passed, ML minus counts, paired bootstrap (BOOTSTRAP_RESAMPLES,
#      SOURCE_DECISION_CONFIDENCE): range entirely below 0 -> "model" wins;
#      entirely above 0 -> "counts" wins; includes 0 -> "counts" (simpler, no ML needed)
#   2. the winner's mean extra length must be <= (MAX_DETOUR_RATIO - 1) x 100 %;
#      if not, the other source if it is; if neither, re-tune with smaller weights
SOURCE_DECISION_CONFIDENCE: float = 0.95
# Team decision (Dec 6): "model". The comparison found no clear difference in
# real crimes at route corners (ML 22, counts 20, of 85 on the shortest routes),
# so the rule above said "counts"; the team chose the ML risk as the better
# predictor (Phase 3). If the ML scores are missing, user_routes falls back to
# "counts" with a warning.
USER_CRIME_SOURCE: str = "model"
USER_PATH_LABELS: dict[str, str] = {
    "shortest": "Shortest",
    "fewest_incidents": "Fewest past incidents",
    "best_lit": "Best lit",
}
PRESET_RESULTS: Path = RESULTS / "preset_results.csv"     # one row per (trip, path)
PRESET_SUMMARY: Path = RESULTS / "preset_summary.csv"     # averages per path
PRESET_DECISION: Path = RESULTS / "preset_decision.csv"   # the crime-source rule, applied

# Turning a clicked point into a start/end intersection (routing.nearest_node)
INTERSECTION_SNAP_M: float = 15.0   # an intersection this close is used directly
ROUTE_SNAP_MAX_M: float = 200.0     # farther than this from every street = outside the map

# Scored graphs: the Phase 2 graphs plus model_risk_score (routing.attach_model_risk),
# saved once so routing never has to re-score them.
STREET_GRAPH_EVAL_ML: Path = DATA_PROCESSED / "street_graph_eval_ml.graphml"   # eval graph + NODE_RISK_EVAL
STREET_GRAPH_DEMO_ML: Path = DATA_PROCESSED / "street_graph_demo_ml.graphml"   # demo graph + NODE_RISK_DEMO

# ---------------------------------------------------------------------------
# Evaluation (Phase 6)
# ---------------------------------------------------------------------------
EVAL_N_TRIPS: int = 100
TRIP_MIN_M: float = 500.0
TRIP_MAX_M: float = 3000.0
RANDOM_SEED: int = 42
# Phase 4, check 2 (fixed BEFORE Phase 6 is run): Route 3 passes fewer real
# Oct-Dec 2025 crimes than Route 2 for about the same extra distance:
#   fewer:      total crimes passed (Route 3 - Route 2) < 0, and the upper end of
#               its paired bootstrap range (BOOTSTRAP_RESAMPLES, resampling trips)
#               at CHECK2_CONFIDENCE is below 0
#   same extra: |mean extra % of Route 3 - mean extra % of Route 2| <= CHECK2_MAX_EXTRA_GAP_PCT
CHECK2_CONFIDENCE: float = 0.95
CHECK2_MAX_EXTRA_GAP_PCT: float = 2.0

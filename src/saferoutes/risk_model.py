"""Phase 3: the machine learning model.

Predicts, for every intersection, the chance of at least one night-time
crime against the person in the next config.LABEL_MONTHS (3) months.

How it works
------------
1. Training table: one row per (intersection, cut-off), with a cut-off on the
   1st of every month from TRAIN_FIRST_CUTOFF to TEST_CUTOFF, plus DEMO_CUTOFF.
   Features use only months BEFORE the cut-off; the label uses the 3 months
   starting AT the cut-off. Every intersection in the graph gets a row, not
   only ones with past crime.
   The counts are put in an (intersection x month) grid once, as running
   totals, so every window ("crimes in the last 12 months") is one subtraction.
2. Split by date: train (cut-offs up to TRAIN_LAST_CUTOFF), validation
   (VALIDATION_CUTOFF), test (TEST_CUTOFF, scored ONCE with --final-test).
3. Models: the simple-count baseline (pn_12m), logistic regression and
   gradient boosting, all class-weighted. Settings are compared on validation
   (AUC); the best ML model is kept.
4. Health checks: train vs validation AUC (overfitting); leakage = the
   model beats the best single feature by an implausible margin
   (LEAKAGE_ERROR_SHARE); shuffled labels = the real model must beat every
   shuffled-label run by SHUFFLED_MIN_GAP; ablation. Scores are also reported
   on "active" corners only (any past crime or call), because the many
   corners with no activity at all make the all-corner AUC look higher.
5. Calibration: class weighting makes raw probabilities far too high, so a
   Platt step (logistic fit on the logit) is fitted on the VALIDATION
   predictions of the model trained on train only. The eval model is then
   refitted on every row whose labels end before TEST_CUTOFF (train +
   validation), the demo model on every row whose labels end before
   DEMO_CUTOFF, and both reuse that calibrator. (Validation can't calibrate
   a model it was trained on.) Platt keeps the ranking, so AUC and PAI are
   unchanged by it.
6. Outputs: node_risk_eval (TEST_CUTOFF) and node_risk_demo (DEMO_CUTOFF) for
   every intersection, the model file, and result tables for the report.

Inputs:  config.STREET_GRAPH_EVAL, CRIME_COUNTS_MONTHLY, LIGHTS_CLEAN
         (required); CALL_COUNTS_MONTHLY, STOPS_CLEAN, VENUES_CLEAN (optional:
         their features are left out if the file is missing)
Outputs: config.TRAINING_TABLE, MODEL_FILE, NODE_RISK_EVAL, NODE_RISK_DEMO,
         EXPERIMENT_LOG, MODEL_SCORES, ABLATION_RESULTS, SINGLE_FEATURE_AUC,
         HEALTH_CHECKS, CALIBRATION_TABLE,
         and with --final-test: TEST_SCORES, DECISION_GATE_CHECK1
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import geopandas as gpd
import joblib
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from saferoutes import config, street_graph

# Feature columns, grouped so we can remove one group at a time (ablation).
# pn = night-time crimes against the person (the thing we predict).
FEATURE_GROUPS: dict[str, list[str]] = {
    "history": ["pn_1m", "pn_3m", "pn_12m", "pn_36m", "pn_decayed"],
    "activity": ["all_12m", "property_12m", "mischief_12m", "theft_12m"],
    "neighbours": ["neighbour_pn_12m", "neighbour_all_12m"],          # within NEIGHBOUR_RADIUS_M
    "lighting": ["lights_50m", "avg_lights_per_100m", "min_lights_per_100m"],
    "street_form": ["n_streets", "n_main_roads", "has_path", "intersections_250m"],
    "season": ["month_sin", "month_cos"],                             # month of the cut-off
    "busyness": ["stops_200m", "sheltered_stops_200m",                # stops_clean (optional)
                 "venues_100m"],                                      # venues_clean (optional)
    "calls": ["calls_night_citizen_3m", "calls_night_citizen_12m",    # call_counts_monthly (optional)
              "calls_night_urgent_12m"],
    # future: "night_trips_per_hour" (needs the GTFS timetable)
}
# Features the logistic regression uses as they are (not log-transformed):
# they can be negative or are already 0/1.
NOT_LOGGED: frozenset[str] = frozenset({"has_path", "month_sin", "month_cos"})

CRIME_COUNT_COLUMNS: tuple[str, ...] = ("n_person_night", "n_all", "n_property", "n_mischief", "n_theft")
CALL_COUNT_COLUMNS: tuple[str, ...] = ("n_calls_night_citizen", "n_calls_night_urgent", "n_calls_all")

BASELINE_NAME = "baseline (pn_12m)"

# Groups whose columns are past counts at the corner: a row is "active" if any is > 0.
ACTIVITY_GROUPS: tuple[str, ...] = ("history", "activity", "calls")


def all_features(groups: dict[str, list[str]] = FEATURE_GROUPS) -> list[str]:
    """Flatten feature groups into one list of column names."""
    return [column for columns in groups.values() for column in columns]


def available_groups(table: pd.DataFrame, groups: dict[str, list[str]] = FEATURE_GROUPS) -> dict[str, list[str]]:
    """The feature groups, keeping only columns that are in `table` (optional
    inputs that were missing leave their columns out). Empty groups are dropped."""
    kept = {name: [c for c in columns if c in table.columns] for name, columns in groups.items()}
    return {name: columns for name, columns in kept.items() if columns}


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------
def month_index(d: date) -> int:
    """Months from config.DATA_START to d (DATA_START's month = 0)."""
    return (d.year - config.DATA_START.year) * 12 + d.month - config.DATA_START.month


N_MONTHS: int = month_index(config.DATA_END) + 1     # months of data (2018-01 .. 2025-12)


def add_months(d: date, n: int) -> date:
    """The 1st of the month n months after d's month."""
    total = d.year * 12 + d.month - 1 + n
    return date(total // 12, total % 12 + 1, 1)


def make_cutoffs(first: date, last: date) -> list[date]:
    """The 1st of every month from `first` to `last`, inclusive."""
    if first.day != 1 or last.day != 1:
        raise ValueError("cut-offs must be the 1st of a month")
    return [add_months(first, i) for i in range(month_index(last) - month_index(first) + 1)]


def table_cutoffs() -> list[date]:
    """Every cut-off the training table needs: monthly from TRAIN_FIRST_CUTOFF
    to TEST_CUTOFF, plus DEMO_CUTOFF (features only: its labels are in the future)."""
    return make_cutoffs(config.TRAIN_FIRST_CUTOFF, config.TEST_CUTOFF) + [config.DEMO_CUTOFF]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
@dataclass
class Inputs:
    """Everything Phase 3 reads. Optional tables are None when missing."""

    G: nx.MultiDiGraph
    crime_counts: pd.DataFrame
    lights: gpd.GeoDataFrame
    call_counts: pd.DataFrame | None = None
    stops: gpd.GeoDataFrame | None = None
    venues: gpd.GeoDataFrame | None = None


def load_inputs() -> Inputs:
    """Read the Phase 1 and 2 files. Node-ID files are checked against the
    graph's map ID (street_graph.read_node_table)."""
    G = street_graph.load_graph(config.STREET_GRAPH_EVAL)
    crime_counts = street_graph.read_node_table(config.CRIME_COUNTS_MONTHLY, G)
    lights = gpd.read_parquet(config.LIGHTS_CLEAN)

    def optional_node_table(path: Path) -> pd.DataFrame | None:
        """Read an optional per-intersection file for this map, or warn and return None if it is missing."""
        if path.exists():
            return street_graph.read_node_table(path, G)
        warnings.warn(f"{path.name} not found: its features are left out.", stacklevel=3)
        return None

    def optional_points(path: Path) -> gpd.GeoDataFrame | None:
        """Read an optional point file (bus stops, bars), or warn and return None if it is missing."""
        if path.exists():
            return gpd.read_parquet(path)
        warnings.warn(f"{path.name} not found: its features are left out.", stacklevel=3)
        return None

    return Inputs(
        G=G,
        crime_counts=crime_counts,
        lights=lights,
        call_counts=optional_node_table(config.CALL_COUNTS_MONTHLY),
        stops=optional_points(config.STOPS_CLEAN),
        venues=optional_points(config.VENUES_CLEAN),
    )


# ---------------------------------------------------------------------------
# Building the training table
# ---------------------------------------------------------------------------
@dataclass
class MonthlyGrid:
    """Monthly counts as running totals: cum[col][i, j] = total of node i over
    the months BEFORE month j (j = 0 .. N_MONTHS). A window is one subtraction."""

    node_ids: np.ndarray
    cum: dict[str, np.ndarray]

    def window(self, column: str, cutoff_month: int, months: int) -> np.ndarray:
        """Total over the `months` months just before cutoff_month."""
        totals = self.cum[column]
        return totals[:, cutoff_month] - totals[:, max(cutoff_month - months, 0)]

    def ahead(self, column: str, cutoff_month: int, months: int) -> np.ndarray | None:
        """Total over the `months` months starting AT cutoff_month, or None if
        they go past the end of the data."""
        if cutoff_month + months > N_MONTHS:
            return None
        totals = self.cum[column]
        return totals[:, cutoff_month + months] - totals[:, cutoff_month]

    def monthly(self, column: str, cutoff_month: int) -> np.ndarray:
        """The plain monthly counts (node x month) for months before cutoff_month."""
        return np.diff(self.cum[column][:, : cutoff_month + 1], axis=1)


def monthly_grid(counts: pd.DataFrame, node_ids: np.ndarray, columns: tuple[str, ...]) -> MonthlyGrid:
    """Put a monthly count table (node_id, month, <columns>) into a MonthlyGrid.
    Months outside DATA_START..DATA_END are ignored."""
    row = pd.Index(node_ids).get_indexer(counts["node_id"])
    month = pd.to_datetime(counts["month"])
    col = ((month.dt.year - config.DATA_START.year) * 12 + month.dt.month - config.DATA_START.month).to_numpy()
    keep = (row >= 0) & (col >= 0) & (col < N_MONTHS)
    if (row < 0).any():
        warnings.warn(f"{int((row < 0).sum())} count rows have a node_id that is not in the graph; ignored.",
                      stacklevel=2)

    cum = {}
    for column in columns:
        grid = np.zeros((len(node_ids), N_MONTHS), dtype=np.float32)
        np.add.at(grid, (row[keep], col[keep]), counts[column].to_numpy(dtype=np.float32)[keep])
        totals = np.zeros((len(node_ids), N_MONTHS + 1), dtype=np.float32)
        np.cumsum(grid, axis=1, out=totals[:, 1:])
        cum[column] = totals
    return MonthlyGrid(node_ids, cum)


def neighbour_matrix(node_xy: np.ndarray, radius_m: float = config.NEIGHBOUR_RADIUS_M) -> sparse.csr_matrix:
    """(N x N) 0/1 matrix: 1 where two different intersections are within
    radius_m (straight line). matrix @ values = sum over each node's neighbours."""
    pairs = cKDTree(node_xy).query_pairs(radius_m, output_type="ndarray")
    i = np.concatenate([pairs[:, 0], pairs[:, 1]])
    j = np.concatenate([pairs[:, 1], pairs[:, 0]])
    n = len(node_xy)
    return sparse.csr_matrix((np.ones(len(i), dtype=np.float32), (i, j)), shape=(n, n))


def _unique_positions(points: gpd.GeoDataFrame, step: float = config.LIGHT_POSITION_ROUND_M) -> np.ndarray:
    """(x, y) of each distinct position, rounded to `step` (same rule as Phase 2's
    lighting: records sharing a pole count once)."""
    xy = np.column_stack([points.geometry.x, points.geometry.y])
    return np.unique(np.round(xy / step) * step, axis=0)


def _count_within(points_xy: np.ndarray, node_xy: np.ndarray, radius_m: float) -> np.ndarray:
    """How many points are within radius_m of each node."""
    if len(points_xy) == 0:
        return np.zeros(len(node_xy), dtype=np.float32)
    return cKDTree(points_xy).query_ball_point(node_xy, radius_m, return_length=True).astype(np.float32)


def _points_xy(points: gpd.GeoDataFrame) -> np.ndarray:
    """The x, y coordinates of `points` as an (n, 2) array; refuses points that are not in
    config.CRS_METRES."""
    if points.crs != config.CRS_METRES:
        raise ValueError(f"points are in {points.crs}, expected {config.CRS_METRES}")
    return np.column_stack([points.geometry.x, points.geometry.y])


def build_static_node_features(
    G: nx.MultiDiGraph,
    node_ids: np.ndarray,
    neighbours: sparse.csr_matrix,
    lights: gpd.GeoDataFrame,
    stops: gpd.GeoDataFrame | None = None,
    venues: gpd.GeoDataFrame | None = None,
) -> pd.DataFrame:
    """Features that don't change over time, one row per node (in node_ids order).

    Street numbers are summarized over the streets leaving the intersection
    (the walk graph has both directions, so out-edges cover every street):
        avg_lights_per_100m   length-weighted average lights_per_100m
        min_lights_per_100m   the darkest street
        n_main_roads          streets whose street_type is in config.MAIN_ROAD_TYPES
        has_path              1 if any street is isolated (path, alley, underpass...)
        n_streets             OSMnx street_count
        intersections_250m    other intersections within NEIGHBOUR_RADIUS_M (how dense the area is)
    Points near the intersection:
        lights_50m            distinct light positions within LIGHTS_NEAR_NODE_M
        stops_200m, sheltered_stops_200m   bus stops within STOPS_NEAR_NODE_M (if stops given)
        venues_100m           bars and pubs within VENUES_NEAR_NODE_M (if venues given)
    """
    edges = pd.DataFrame(
        [(u, float(d.get("length", 0.0)), float(d.get("lights_per_100m", 0.0)),
          d.get("street_type") in config.MAIN_ROAD_TYPES, int(d.get("isolated", 0)))
         for u, _, d in G.edges(data=True)],
        columns=["node_id", "length", "lights_per_100m", "is_main", "isolated"],
    )
    edges["lit_length"] = edges["lights_per_100m"] * edges["length"]
    by_node = edges.groupby("node_id")
    length = by_node["length"].sum()
    street = pd.DataFrame({
        "avg_lights_per_100m": (by_node["lit_length"].sum() / length.where(length > 0)).fillna(
            by_node["lights_per_100m"].mean()),
        "min_lights_per_100m": by_node["lights_per_100m"].min(),
        "n_main_roads": by_node["is_main"].sum(),
        "has_path": by_node["isolated"].max(),
    }).reindex(node_ids).fillna(0.0)

    node_xy = np.array([(G.nodes[n]["x"], G.nodes[n]["y"]) for n in node_ids])
    static = pd.DataFrame({"node_id": node_ids})
    for column in street.columns:
        static[column] = street[column].to_numpy(dtype=np.float32)
    static["n_streets"] = np.array(
        [G.nodes[n].get("street_count", G.out_degree(n)) for n in node_ids], dtype=np.float32)
    static["intersections_250m"] = np.asarray(neighbours.sum(axis=1)).ravel().astype(np.float32)
    static["lights_50m"] = _count_within(_unique_positions(lights), node_xy, config.LIGHTS_NEAR_NODE_M)

    if stops is not None:
        stops_xy = _points_xy(stops)
        static["stops_200m"] = _count_within(stops_xy, node_xy, config.STOPS_NEAR_NODE_M)
        sheltered = stops["has_shelter"].fillna(False).to_numpy(dtype=bool)
        static["sheltered_stops_200m"] = _count_within(stops_xy[sheltered], node_xy, config.STOPS_NEAR_NODE_M)
    if venues is not None:
        static["venues_100m"] = _count_within(_points_xy(venues), node_xy, config.VENUES_NEAR_NODE_M)
    return static


def build_time_features(
    crime: MonthlyGrid,
    cutoff: date,
    neighbours: sparse.csr_matrix,
    calls: MonthlyGrid | None = None,
    half_life_months: float = config.DECAY_HALF_LIFE_MONTHS,
) -> dict[str, np.ndarray]:
    """Crime-history features for every node at ONE cut-off, from months
    BEFORE the cut-off only, plus the season of the cut-off.

    pn_decayed = sum of past monthly pn counts, a crime `half_life_months`
    old counting half (last month counts fully).
    """
    c = month_index(cutoff)
    if not 0 < c <= N_MONTHS:
        raise ValueError(f"cut-off {cutoff} is outside the data ({config.DATA_START} .. {config.DATA_END})")
    f: dict[str, np.ndarray] = {
        "pn_1m": crime.window("n_person_night", c, 1),
        "pn_3m": crime.window("n_person_night", c, 3),
        "pn_12m": crime.window("n_person_night", c, 12),
        "pn_36m": crime.window("n_person_night", c, 36),
        "all_12m": crime.window("n_all", c, 12),
        "property_12m": crime.window("n_property", c, 12),
        "mischief_12m": crime.window("n_mischief", c, 12),
        "theft_12m": crime.window("n_theft", c, 12),
    }
    age = c - np.arange(c)                                    # 1 = last month before the cut-off
    weights = (0.5 ** ((age - 1) / half_life_months)).astype(np.float32)
    f["pn_decayed"] = crime.monthly("n_person_night", c) @ weights
    f["neighbour_pn_12m"] = neighbours @ f["pn_12m"]
    f["neighbour_all_12m"] = neighbours @ f["all_12m"]
    if calls is not None:
        f["calls_night_citizen_3m"] = calls.window("n_calls_night_citizen", c, 3)
        f["calls_night_citizen_12m"] = calls.window("n_calls_night_citizen", c, 12)
        f["calls_night_urgent_12m"] = calls.window("n_calls_night_urgent", c, 12)
    n = len(crime.node_ids)
    angle = 2 * np.pi * (cutoff.month - 1) / 12
    f["month_sin"] = np.full(n, np.sin(angle), dtype=np.float32)
    f["month_cos"] = np.full(n, np.cos(angle), dtype=np.float32)
    return {name: np.asarray(values, dtype=np.float32) for name, values in f.items()}


def build_labels(
    crime: MonthlyGrid,
    cutoff: date,
    label_months: int = config.LABEL_MONTHS,
) -> tuple[np.ndarray, np.ndarray]:
    """(label, n_future) for every node at one cut-off: n_future = night
    person-crimes in the `label_months` months starting at the cut-off,
    label = 1 if any. Both are NaN if those months go past DATA_END."""
    future = crime.ahead("n_person_night", month_index(cutoff), label_months)
    if future is None:
        nan = np.full(len(crime.node_ids), np.nan, dtype=np.float32)
        return nan, nan.copy()
    return (future > 0).astype(np.float32), future.astype(np.float32)


def build_training_table(inputs: Inputs, cutoffs: list[date] | None = None) -> pd.DataFrame:
    """One row per (intersection, cut-off): node_id, cutoff, features, label, n_future.
    Every intersection in the graph gets a row at every cut-off."""
    cutoffs = cutoffs or table_cutoffs()
    G = inputs.G
    node_ids = np.array(sorted(G.nodes), dtype=np.int64)
    node_xy = np.array([(G.nodes[n]["x"], G.nodes[n]["y"]) for n in node_ids])
    neighbours = neighbour_matrix(node_xy)

    static = build_static_node_features(G, node_ids, neighbours, inputs.lights, inputs.stops, inputs.venues)
    crime = monthly_grid(inputs.crime_counts, node_ids, CRIME_COUNT_COLUMNS)
    calls = (monthly_grid(inputs.call_counts, node_ids, CALL_COUNT_COLUMNS)
             if inputs.call_counts is not None else None)

    frames = []
    for cutoff in cutoffs:
        label, n_future = build_labels(crime, cutoff)
        frame = static.copy()
        frame.insert(1, "cutoff", pd.Timestamp(cutoff))
        for name, values in build_time_features(crime, cutoff, neighbours, calls).items():
            frame[name] = values
        frame["label"] = label
        frame["n_future"] = n_future
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    order = ["node_id", "cutoff", *all_features(available_groups(table)), "label", "n_future"]
    return table[order]


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def labelled_before(table: pd.DataFrame, end: date, label_months: int = config.LABEL_MONTHS) -> pd.DataFrame:
    """Rows whose label months all end before `end` (so nothing at or after
    `end` is used). E.g. end = TEST_CUTOFF keeps cut-offs up to Jul 1, 2025."""
    last_cutoff = pd.Timestamp(add_months(end, -label_months))
    return table[(table["cutoff"] <= last_cutoff) & table["label"].notna()]


def split_by_cutoff(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into (train, validation, test) using the dates in config.

    train:      cutoff <= config.TRAIN_LAST_CUTOFF
    validation: cutoff == config.VALIDATION_CUTOFF
    test:       cutoff == config.TEST_CUTOFF   (score it ONCE, at the very end)
    Checks the label months of one part never reach into the next.
    """
    if add_months(config.TRAIN_LAST_CUTOFF, config.LABEL_MONTHS) > config.VALIDATION_CUTOFF:
        raise ValueError("training labels would overlap the validation period")
    if add_months(config.VALIDATION_CUTOFF, config.LABEL_MONTHS) > config.TEST_CUTOFF:
        raise ValueError("validation labels would overlap the test period")
    train = table[(table["cutoff"] <= pd.Timestamp(config.TRAIN_LAST_CUTOFF)) & table["label"].notna()]
    validation = table[table["cutoff"] == pd.Timestamp(config.VALIDATION_CUTOFF)]
    test = table[table["cutoff"] == pd.Timestamp(config.TEST_CUTOFF)]
    return train, validation, test


def rows_at(table: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """The rows of one cut-off."""
    return table[table["cutoff"] == pd.Timestamp(cutoff)]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """Which model and which settings: kind is "logistic" or "boosting"."""

    kind: str
    params: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        """A readable name with the settings, e.g. 'boosting(learning_rate=0.05, ...)', used in logs and
        tables."""
        settings = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.kind}({settings})"


def candidate_specs() -> list[ModelSpec]:
    """Every model setting tried on validation (grids in config)."""
    return ([ModelSpec("logistic", {"C": c}) for c in config.LOGISTIC_C_GRID]
            + [ModelSpec("boosting", dict(p)) for p in config.BOOSTING_GRID])


def make_estimator(spec: ModelSpec, features: list[str]):
    """An unfitted sklearn model for `spec`, class-weighted ("balanced").

    logistic: log(1 + x) on the counts, then scaling, then logistic regression.
    boosting: HistGradientBoostingClassifier with a fixed number of rounds (no
              early stopping: its random inner split would mix months).
    """
    if spec.kind == "logistic":
        logged = [f for f in features if f not in NOT_LOGGED]
        prepare = ColumnTransformer(
            [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), logged)],
            remainder="passthrough",
        )
        return Pipeline([
            ("prepare", prepare),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=spec.params.get("C", 1.0), class_weight="balanced", max_iter=2000)),
        ])
    if spec.kind == "boosting":
        return HistGradientBoostingClassifier(
            **spec.params, class_weight="balanced", early_stopping=False, random_state=config.RANDOM_SEED)
    raise ValueError(f"unknown model kind {spec.kind!r}")


def fit(spec: ModelSpec, rows: pd.DataFrame, features: list[str]):
    """Train `spec` on rows (label must be present)."""
    estimator = make_estimator(spec, features)
    estimator.fit(rows[features], rows["label"].astype(int))
    return estimator


def predict_proba(estimator, table: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Raw (uncalibrated) probability of label 1 for every row."""
    return estimator.predict_proba(table[features])[:, 1]


def naive_scores(table: pd.DataFrame) -> np.ndarray:
    """Baseline: score = night person-crimes in the last 12 months (pn_12m)."""
    return table["pn_12m"].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def pai_at(scores: np.ndarray, n_future: np.ndarray, top_share: float = 0.05) -> float:
    """Predictive Accuracy Index: share of future crimes in the riskiest
    `top_share` of intersections, divided by `top_share`. 1 = random.

    Ties are handled fairly: if the cut line falls inside a group of equal
    scores (common for the baseline, where most scores are 0), that group
    contributes in proportion to how much of it fits, i.e. the average over
    every random tie-break.
    """
    scores = np.asarray(scores, dtype=float)
    n_future = np.asarray(n_future, dtype=float)
    total = n_future.sum()
    if total == 0:
        return float("nan")
    k = top_share * len(scores)
    _, group, count = np.unique(-scores, return_inverse=True, return_counts=True)   # highest score first
    crimes = np.bincount(group, weights=n_future)
    before = np.cumsum(count) - count
    taken = np.clip(k - before, 0, count)
    captured = (crimes * taken / count).sum()
    return float(captured / total / top_share)


def active_rows(table: pd.DataFrame) -> np.ndarray:
    """True for rows with ANY past crime or call at the corner (any column of
    ACTIVITY_GROUPS > 0). Corners with no activity at all are easy to rank
    low, so scores on active rows show how well the hard part is done."""
    columns = [c for g in ACTIVITY_GROUPS for c in FEATURE_GROUPS[g] if c in table.columns]
    return (table[columns].to_numpy() > 0).any(axis=1)


def evaluate_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    n_future: np.ndarray,
    scores_are_probabilities: bool = True,
    active: np.ndarray | None = None,
) -> dict[str, float]:
    """Returns {"auc", "pr_auc", "pai_5"}, "brier" for calibrated probabilities,
    and with an `active` mask (see active_rows) "auc_active" and "pr_auc_active":
    the same scores on active corners only."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    result = {
        "auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "pai_5": pai_at(scores, n_future, 0.05),
    }
    if scores_are_probabilities:
        result["brier"] = float(brier_score_loss(labels, scores))
    if active is not None:
        active = np.asarray(active, dtype=bool)
        y = labels[active]
        both_classes = y.size and y.min() != y.max()
        result["auc_active"] = float(roc_auc_score(y, scores[active])) if both_classes else float("nan")
        result["pr_auc_active"] = float(average_precision_score(y, scores[active])) if both_classes else float("nan")
    return result


def single_feature_aucs(table: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Validation AUC of every feature used on its own as a score (no model).
    AUC is taken as max(AUC, 1 - AUC), as a feature may rank either way.
    Returns columns: feature, auc, sorted best first."""
    labels = table["label"].astype(int)
    rows = []
    for f in features:
        values = table[f].to_numpy(dtype=float)
        auc = float(roc_auc_score(labels, values)) if np.ptp(values) > 0 else 0.5
        rows.append({"feature": f, "auc": max(auc, 1 - auc)})
    return pd.DataFrame(rows).sort_values("auc", ascending=False, ignore_index=True)


def suspect_leakage(model_auc: float, best_single_auc: float,
                    error_share: float | None = None) -> bool:
    """True if the model removes an implausibly large share of the error the
    best single feature leaves (config.LEAKAGE_ERROR_SHARE):
        (1 - model_auc) < error_share * (1 - best_single_auc)"""
    error_share = config.LEAKAGE_ERROR_SHARE if error_share is None else error_share
    return bool((1 - model_auc) < error_share * (1 - best_single_auc))


def bootstrap_ci(
    labels: np.ndarray,
    n_future: np.ndarray,
    scores: dict[str, np.ndarray],
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.RANDOM_SEED,
    reference: str | None = None,
) -> pd.DataFrame:
    """95% confidence ranges for AUC, PR-AUC and PAI@5% of several score sets,
    by re-sampling intersections (the SAME resamples for every score set, so
    they can be compared). With `reference`, also the range of each set's
    difference from it (paired).

    Returns columns: scores, metric, value, low, high.
    """
    labels = np.asarray(labels, dtype=int)
    n_future = np.asarray(n_future, dtype=float)
    metrics: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], float]] = {
        "auc": lambda y, s, nf: roc_auc_score(y, s),
        "pr_auc": lambda y, s, nf: average_precision_score(y, s),
        "pai_5": lambda y, s, nf: pai_at(s, nf, 0.05),
    }
    rng = np.random.default_rng(seed)
    n = len(labels)
    draws: dict[tuple[str, str], list[float]] = {(name, m): [] for name in scores for m in metrics}
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        y = labels[idx]
        if y.min() == y.max():               # no positives (or no negatives) in this resample
            continue
        for name, s in scores.items():
            for m, fn in metrics.items():
                draws[(name, m)].append(fn(y, s[idx], n_future[idx]))

    rows = []
    for (name, m), values in draws.items():
        point = metrics[m](labels, scores[name], n_future)
        values = np.array(values)
        rows.append({"scores": name, "metric": m, "value": point,
                     "low": np.percentile(values, 2.5), "high": np.percentile(values, 97.5)})
        if reference is not None and name != reference:
            diff = values - np.array(draws[(reference, m)])
            ref_point = metrics[m](labels, scores[reference], n_future)
            rows.append({"scores": f"{name} minus {reference}", "metric": m, "value": point - ref_point,
                         "low": np.percentile(diff, 2.5), "high": np.percentile(diff, 97.5)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """log(p / (1 - p)), with p clipped away from 0 and 1 so the result stays finite."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


@dataclass
class PlattCalibrator:
    """calibrated = sigmoid(a * logit(raw) + b). Keeps the order of the scores."""

    a: float = 1.0
    b: float = 0.0

    @classmethod
    def fit(cls, raw: np.ndarray, labels: np.ndarray) -> PlattCalibrator:
        """Fit a and b on (raw score, label) pairs with a one-feature logistic regression on logit(raw)."""
        model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw).reshape(-1, 1), np.asarray(labels, int))
        return cls(float(model.coef_[0, 0]), float(model.intercept_[0]))

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        """Turn raw model scores into calibrated probabilities."""
        return 1 / (1 + np.exp(-(self.a * _logit(raw) + self.b)))


def calibration_check(labels: np.ndarray, probability: np.ndarray) -> dict[str, float | bool]:
    """Is `probability` honest? Returns
        ratio  = mean predicted / observed share of 1s (1 = right on average)
        slope  = slope of a logistic fit of label on logit(probability) (1 = right spread)
        passes = both inside config.CALIBRATION_RATIO_RANGE / CALIBRATION_SLOPE_RANGE
    """
    labels = np.asarray(labels, dtype=int)
    ratio = float(np.mean(probability) / labels.mean())
    slope = PlattCalibrator.fit(probability, labels).a
    low_r, high_r = config.CALIBRATION_RATIO_RANGE
    low_s, high_s = config.CALIBRATION_SLOPE_RANGE
    return {"ratio": ratio, "slope": slope,
            "passes": bool(low_r <= ratio <= high_r and low_s <= slope <= high_s)}


def calibration_table(labels: np.ndarray, probability: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed by risk group (deciles of the probability).
    Returns columns: group (1 = lowest risk), n, mean_predicted, observed."""
    frame = pd.DataFrame({"label": np.asarray(labels, dtype=float), "p": probability})
    frame["group"] = pd.qcut(frame["p"].rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    out = frame.groupby("group", observed=True).agg(
        n=("label", "size"), mean_predicted=("p", "mean"), observed=("label", "mean"))
    return out.reset_index()


# ---------------------------------------------------------------------------
# The saved model and risk per intersection
# ---------------------------------------------------------------------------
@dataclass
class RiskModel:
    """A trained model ready to use: estimator + calibrator + the features it needs."""

    spec: ModelSpec
    features: list[str]
    estimator: object
    calibrator: PlattCalibrator
    trained_on: str          # e.g. "cut-offs 2022-01-01 .. 2025-07-01 (3,700,000 rows)"
    map_id: str

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Calibrated probability for every row."""
        return self.calibrator(predict_proba(self.estimator, table, self.features))


def predict_node_risk(model: RiskModel, rows_at_cutoff: pd.DataFrame, G: nx.MultiDiGraph) -> pd.DataFrame:
    """Risk for every intersection at one cut-off.

    Returns columns: node_id, probability (calibrated), risk_score
    (probability / mean probability, so 1 = city average). Raises ValueError
    if the rows are not exactly one row per intersection of G at one cut-off.
    Routing uses `probability` (street_graph.street_scores puts it on the same
    scale as crime_score); risk_score is for tables and the report.
    """
    if rows_at_cutoff["cutoff"].nunique() != 1:
        raise ValueError("predict_node_risk needs the rows of exactly one cut-off")
    if set(rows_at_cutoff["node_id"]) != set(G.nodes) or rows_at_cutoff["node_id"].duplicated().any():
        raise ValueError("predict_node_risk needs exactly one row per intersection in the graph")
    probability = model.predict(rows_at_cutoff)
    return pd.DataFrame({
        "node_id": rows_at_cutoff["node_id"].to_numpy(),
        "probability": probability,
        "risk_score": probability / probability.mean(),
    })


def save_model(models: dict[str, RiskModel], path: Path | None = None) -> None:
    """Save the trained models ({"eval": ..., "demo": ...}) with joblib (default: config.MODEL_FILE)."""
    path = path or config.MODEL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, path)


def load_model(path: Path | None = None) -> dict[str, RiskModel]:
    """Load the models saved by save_model (default: config.MODEL_FILE)."""
    path = path or config.MODEL_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run 'python scripts/03_train_model.py' first.")
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Health checks and logging
# ---------------------------------------------------------------------------
def sample_rows(rows: pd.DataFrame, max_rows: int, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """A random sample of at most max_rows rows (all rows if fewer)."""
    return rows if len(rows) <= max_rows else rows.sample(max_rows, random_state=seed)


def shuffled_label_auc(
    spec: ModelSpec,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
    seed: int = config.RANDOM_SEED,
) -> float:
    """Retrain on a sample of training rows with shuffled labels; return the
    validation AUC (against the TRUE validation labels)."""
    shuffled = sample_rows(train, config.HEALTH_CHECK_MAX_ROWS, seed).copy()
    shuffled["label"] = np.random.default_rng(seed).permutation(shuffled["label"].to_numpy())
    estimator = fit(spec, shuffled, features)
    return float(roc_auc_score(validation["label"].astype(int), predict_proba(estimator, validation, features)))


def shuffled_label_check(
    spec: ModelSpec,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
    real_auc: float,
    seeds: tuple[int, ...] | None = None,
    min_gap: float | None = None,
) -> dict[str, object]:
    """Shuffled-label check, one run per seed (config.SHUFFLED_SEEDS).

    With labels this rare the shuffled AUC is NOT about 0.5: a model fitted to
    random labels gives the few, unusual busiest corners (where the real cases
    are) below-average scores by chance, every time, so it lands well below
    0.5. What the check must show is that the real model is far better than
    any shuffled run: passes if real_auc - max(shuffled AUCs) >= min_gap
    (config.SHUFFLED_MIN_GAP).
    """
    seeds = config.SHUFFLED_SEEDS if seeds is None else seeds
    min_gap = config.SHUFFLED_MIN_GAP if min_gap is None else min_gap
    aucs = [shuffled_label_auc(spec, train, validation, features, seed) for seed in seeds]
    gap = real_auc - max(aucs)
    return {"shuffled_aucs": aucs, "real_auc": real_auc, "gap": gap, "passes": bool(gap >= min_gap)}


def ablation(
    spec: ModelSpec,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    groups: dict[str, list[str]],
) -> pd.DataFrame:
    """Remove one feature group at a time and record the validation scores.
    Every run (including "none removed") trains on the same sample of
    HEALTH_CHECK_MAX_ROWS training rows, so they are comparable.

    Returns columns: removed_group, auc, pr_auc, pai_5, auc_active, pr_auc_active, auc_change.
    """
    sample = sample_rows(train, config.HEALTH_CHECK_MAX_ROWS)
    rows = []
    for removed in [None, *groups]:
        features = all_features({g: c for g, c in groups.items() if g != removed})
        estimator = fit(spec, sample, features)
        scores = evaluate_scores(validation["label"], predict_proba(estimator, validation, features),
                                 validation["n_future"], scores_are_probabilities=False,
                                 active=active_rows(validation))
        rows.append({"removed_group": removed or "(none)", **scores})
    table = pd.DataFrame(rows)
    table["auc_change"] = table["auc"] - table.loc[0, "auc"]
    return table


def log_run(row: dict[str, object], path: Path | None = None) -> None:
    """Append one experiment (time, stage, model, settings, scores, ...) to the log
    (default: config.EXPERIMENT_LOG, looked up when called so tests can redirect it)."""
    path = path or config.EXPERIMENT_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = pd.DataFrame([{"logged_at": datetime.now().isoformat(timespec="seconds"), **row}])
    if path.exists():
        entry = pd.concat([pd.read_csv(path), entry], ignore_index=True)
    entry.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Running Phase 3
# ---------------------------------------------------------------------------
def _say(message: str, start: float) -> None:
    """Print a progress message with the seconds since `start`."""
    print(f"[{time.time() - start:6.0f} s] {message}", flush=True)


def _describe(rows: pd.DataFrame) -> str:
    """Short description of a set of rows: first and last cut-off and the number of rows."""
    return (f"cut-offs {rows['cutoff'].min():%Y-%m-%d} .. {rows['cutoff'].max():%Y-%m-%d} "
            f"({len(rows):,} rows)")


def run(final_test: bool = False, rerun_test: bool = False) -> dict[str, object]:
    """Run all of Phase 3 and save its outputs (see the module docstring).

    final_test: also score the test cut-off and write the decision-gate check.
                Do this ONCE, when the model is final. Refuses if test scores
                already exist, unless rerun_test (logged).
    Returns a short summary (chosen model, validation scores, health checks).
    """
    if final_test and config.TEST_SCORES.exists() and not rerun_test:
        raise RuntimeError(
            f"{config.TEST_SCORES} already exists: the test cut-off is scored ONCE. "
            "Use --rerun-test to score it again (the re-run is logged).")
    start = time.time()

    # 1. Inputs and the training table
    inputs = load_inputs()
    G = inputs.G
    _say(f"Map: {G.number_of_nodes():,} intersections. Building the training table...", start)
    table = build_training_table(inputs)
    street_graph.save_node_table(table, config.TRAINING_TABLE, G)
    groups = available_groups(table)
    features = all_features(groups)
    train, validation, test = split_by_cutoff(table)
    _say(f"Training table: {len(table):,} rows, {len(features)} features; train {_describe(train)}, "
         f"validation share of 1s {validation['label'].mean():.3%}", start)
    group_names = ",".join(groups)
    y_val, nf_val = validation["label"], validation["n_future"]
    active_val = active_rows(validation)
    _say(f"Active corners (any past crime or call): {active_val.mean():.1%} of validation rows, "
         f"holding {int(y_val[active_val].sum())} of {int(y_val.sum())} cases", start)

    # 2. Baseline and candidate models, compared on validation
    scores_rows = []
    baseline = evaluate_scores(y_val, naive_scores(validation), nf_val, scores_are_probabilities=False,
                               active=active_val)
    scores_rows.append({"model": BASELINE_NAME, "train_auc": float(roc_auc_score(
        train["label"].astype(int), naive_scores(train))), **baseline})
    log_run({"stage": "validation", "model": BASELINE_NAME, "feature_groups": "", **baseline})

    train_sample = sample_rows(train, config.HEALTH_CHECK_MAX_ROWS)
    fitted: dict[str, tuple[ModelSpec, object, np.ndarray]] = {}   # by spec.name
    for spec in candidate_specs():
        estimator = fit(spec, train, features)
        p_val = predict_proba(estimator, validation, features)
        scores = evaluate_scores(y_val, p_val, nf_val, scores_are_probabilities=False, active=active_val)
        train_auc = float(roc_auc_score(train_sample["label"].astype(int),
                                        predict_proba(estimator, train_sample, features)))
        fitted[spec.name] = (spec, estimator, p_val)
        scores_rows.append({"model": spec.name, "train_auc": train_auc, **scores})
        log_run({"stage": "validation", "model": spec.name, "feature_groups": group_names,
                 "n_train_rows": len(train), "train_auc": train_auc, **scores})
        _say(f"{spec.name}: validation AUC {scores['auc']:.3f} (active corners {scores['auc_active']:.3f}), "
             f"PAI@5% {scores['pai_5']:.2f} (train AUC {train_auc:.3f})", start)

    # Leakage: compare every model with the best single feature on its own.
    singles = single_feature_aucs(validation, features)
    singles.to_csv(config.SINGLE_FEATURE_AUC, index=False)
    best_single = singles.iloc[0]
    model_scores = pd.DataFrame(scores_rows)
    model_scores["suspect_leakage"] = [suspect_leakage(a, best_single["auc"]) for a in model_scores["auc"]]
    config.MODEL_SCORES.parent.mkdir(parents=True, exist_ok=True)
    model_scores.to_csv(config.MODEL_SCORES, index=False)
    leakage_limit = 1 - config.LEAKAGE_ERROR_SHARE * (1 - best_single["auc"])
    _say(f"Best single feature: {best_single['feature']} (AUC {best_single['auc']:.3f}); "
         f"a model above AUC {leakage_limit:.3f} would be suspect", start)
    if model_scores["suspect_leakage"].any():
        warnings.warn(f"A model beats the best single feature ({best_single['feature']}, AUC "
                      f"{best_single['auc']:.3f}) by an implausible margin: check for leakage before "
                      f"using these results ({config.MODEL_SCORES}).", stacklevel=2)

    best = max((spec for spec, _, _ in fitted.values()),
               key=lambda s: model_scores.set_index("model").loc[s.name, "auc"])
    best_scores = model_scores.set_index("model").loc[best.name]
    beats_baseline = bool(best_scores["auc"] > baseline["auc"] and best_scores["pai_5"] > baseline["pai_5"])
    _say(f"Chosen: {best.name} (beats the baseline on validation AUC and PAI: {beats_baseline})", start)

    # 3. Health checks
    shuffled = shuffled_label_check(best, train, validation, features, float(best_scores["auc"]))
    for seed, auc in zip(config.SHUFFLED_SEEDS, shuffled["shuffled_aucs"]):
        log_run({"stage": "shuffled labels", "model": best.name, "feature_groups": group_names,
                 "auc": auc, "notes": f"seed {seed}"})
    _say(f"Shuffled-label AUCs {[round(a, 3) for a in shuffled['shuffled_aucs']]}; real model "
         f"{shuffled['real_auc']:.3f}, gap {shuffled['gap']:.3f} "
         f"(needs >= {config.SHUFFLED_MIN_GAP}): {'passes' if shuffled['passes'] else 'FAILS'}", start)
    best_leaks = bool(model_scores.set_index("model").loc[best.name, "suspect_leakage"])
    health = pd.DataFrame([
        {"check": "leakage (vs best single feature)", "value": float(best_scores["auc"]),
         "limit": leakage_limit, "detail": f"best single: {best_single['feature']} {best_single['auc']:.4f}",
         "passes": not best_leaks},
        {"check": "shuffled labels (real AUC minus best shuffled AUC)", "value": shuffled["gap"],
         "limit": config.SHUFFLED_MIN_GAP, "detail": json.dumps([round(a, 4) for a in shuffled["shuffled_aucs"]]),
         "passes": shuffled["passes"]},
        {"check": "overfitting (train AUC minus validation AUC)",
         "value": float(best_scores["train_auc"] - best_scores["auc"]), "limit": float("nan"),
         "detail": "report only", "passes": True},
    ])
    health.to_csv(config.HEALTH_CHECKS, index=False)
    if not shuffled["passes"]:
        warnings.warn("The real model is not far above the shuffled-label runs: check the features "
                      f"({config.HEALTH_CHECKS}).", stacklevel=2)
    ablation_table = ablation(best, train, validation, groups)
    ablation_table.to_csv(config.ABLATION_RESULTS, index=False)
    for _, row in ablation_table.iterrows():
        log_run({"stage": "ablation", "model": best.name, "feature_groups": f"without {row['removed_group']}",
                 "auc": row["auc"], "pr_auc": row["pr_auc"], "pai_5": row["pai_5"]})
    _say("Ablation done:\n" + ablation_table.round(4).to_string(index=False), start)

    # 4. Calibrate on validation (model trained on train only)
    _, _, p_val = fitted[best.name]
    calibrator = PlattCalibrator.fit(p_val, y_val)
    calibrated_val = calibrator(p_val)
    cal_val = calibration_check(y_val, calibrated_val)
    table_val = calibration_table(y_val, calibrated_val).assign(split="validation")
    table_val.to_csv(config.CALIBRATION_TABLE, index=False)
    brier_val = float(brier_score_loss(y_val.astype(int), calibrated_val))
    log_run({"stage": "calibration (validation, in-sample)", "model": best.name,
             "feature_groups": group_names, "brier": brier_val,
             "notes": f"ratio {cal_val['ratio']:.3f}, slope {cal_val['slope']:.3f}"})

    # 5. Refit and predict risk per intersection
    map_id = street_graph.map_id(G)
    models: dict[str, RiskModel] = {}
    for name, end, cutoff, path in [
        ("eval", config.TEST_CUTOFF, config.TEST_CUTOFF, config.NODE_RISK_EVAL),
        ("demo", config.DEMO_CUTOFF, config.DEMO_CUTOFF, config.NODE_RISK_DEMO),
    ]:
        rows = labelled_before(table, end)
        models[name] = RiskModel(best, features, fit(best, rows, features), calibrator, _describe(rows), map_id)
        risk = predict_node_risk(models[name], rows_at(table, cutoff), G)
        street_graph.save_node_table(risk, path, G)
        _say(f"{name} model trained on {_describe(rows)}; saved {path.name} "
             f"(mean probability {risk['probability'].mean():.4f})", start)
    save_model(models)

    summary: dict[str, object] = {
        "chosen_model": best.name,
        "validation": dict(best_scores[["auc", "pr_auc", "pai_5"]]),
        "baseline_validation": baseline,
        "beats_baseline_on_validation": beats_baseline,
        "validation_active_corners": dict(best_scores[["auc_active", "pr_auc_active"]]),
        "baseline_validation_active_corners": {k: baseline[k] for k in ("auc_active", "pr_auc_active")},
        "best_single_feature": {"feature": best_single["feature"], "auc": float(best_single["auc"])},
        "suspect_leakage": best_leaks,
        "shuffled_label_check": shuffled,
        "validation_calibration": cal_val,
    }

    # 6. The test cut-off, ONCE
    if final_test:
        summary["decision_gate_check1"] = final_test_report(models["eval"], test, rerun=rerun_test)
        _say(f"Test scored. Decision gate check 1: {summary['decision_gate_check1']}", start)
    _say("Phase 3 done.", start)
    return summary


def final_test_report(model: RiskModel, test: pd.DataFrame, rerun: bool = False) -> dict[str, object]:
    """Score the eval model and the baseline on the test cut-off with
    bootstrap ranges, check calibration, and write TEST_SCORES,
    CALIBRATION_TABLE (test rows added) and DECISION_GATE_CHECK1.

    Check 1 passes if the model's AUC and PAI@5% ranges are entirely above
    the baseline's (non-overlapping), and calibration passes.
    """
    y, nf = test["label"].to_numpy(), test["n_future"].to_numpy()
    probability = model.predict(test)
    ranges = bootstrap_ci(y, nf, {"model": probability, "baseline": naive_scores(test)}, reference="baseline")
    ranges.to_csv(config.TEST_SCORES, index=False)

    calibration = calibration_check(y, probability)
    active = active_rows(test)
    model_active = evaluate_scores(y, probability, nf, active=active)
    baseline_active = evaluate_scores(y, naive_scores(test), nf, scores_are_probabilities=False, active=active)
    brier = float(brier_score_loss(y.astype(int), probability))
    pd.concat([pd.read_csv(config.CALIBRATION_TABLE) if config.CALIBRATION_TABLE.exists() else None,
               calibration_table(y, probability).assign(split="test")]).to_csv(config.CALIBRATION_TABLE, index=False)

    r = ranges.set_index(["scores", "metric"])
    auc_apart = bool(r.loc[("model", "auc"), "low"] > r.loc[("baseline", "auc"), "high"])
    pai_apart = bool(r.loc[("model", "pai_5"), "low"] > r.loc[("baseline", "pai_5"), "high"])
    check = {
        "model": model.spec.name,
        "auc_model": r.loc[("model", "auc"), "value"], "auc_baseline": r.loc[("baseline", "auc"), "value"],
        "auc_ranges_apart": auc_apart,
        "pai5_model": r.loc[("model", "pai_5"), "value"], "pai5_baseline": r.loc[("baseline", "pai_5"), "value"],
        "pai5_ranges_apart": pai_apart,
        "calibration_ratio": calibration["ratio"], "calibration_slope": calibration["slope"],
        "calibration_passes": calibration["passes"], "brier": brier,
        "check1_passes": auc_apart and pai_apart and calibration["passes"],
        # reported for the write-up, not part of the check
        "auc_active_model": model_active["auc_active"], "auc_active_baseline": baseline_active["auc_active"],
    }
    pd.DataFrame([check]).to_csv(config.DECISION_GATE_CHECK1, index=False)
    log_run({"stage": "TEST (re-run)" if rerun else "TEST", "model": model.spec.name,
             "auc": check["auc_model"], "pai_5": check["pai5_model"], "brier": brier,
             "notes": json.dumps({k: check[k] for k in ("auc_ranges_apart", "pai5_ranges_apart",
                                                        "calibration_passes", "check1_passes")})})
    return check

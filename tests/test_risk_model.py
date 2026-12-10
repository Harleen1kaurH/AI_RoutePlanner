"""Tests for risk_model.py (Phase 3) on small hand-made data.

No data files are needed; run() is tested with every path pointed at a
temporary folder.

Run:  pytest tests/test_risk_model.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from saferoutes import config, risk_model, street_graph

X0, Y0 = 367966.7, 5031560.6   # Elgin & Laurier


def _row_map(n: int = 4, spacing: float = 100.0) -> nx.MultiDiGraph:
    """n intersections in a row, `spacing` m apart, joined by residential streets."""
    G = nx.MultiDiGraph(crs=config.CRS_METRES)
    for i in range(n):
        G.add_node(i, x=X0 + spacing * i, y=Y0, street_count=1 if i in (0, n - 1) else 2)
    for i in range(n - 1):
        for u, v in [(i, i + 1), (i + 1, i)]:
            G.add_edge(u, v, length=spacing, lights_per_100m=2.0, street_type="residential", isolated=0)
    return G


def _counts(rows: list[tuple[int, str, int]]) -> pd.DataFrame:
    """Monthly crime counts from (node_id, "YYYY-MM", n_person_night); the
    other count columns equal n_person_night."""
    frame = pd.DataFrame(rows, columns=["node_id", "month", "n_person_night"])
    frame["month"] = pd.to_datetime(frame["month"] + "-01")
    for column in ("n_all", "n_property", "n_mischief", "n_theft"):
        frame[column] = frame["n_person_night"]
    return frame


def _lights(xy: list[tuple[float, float]]) -> gpd.GeoDataFrame:
    """Street lights at the given positions, in metres."""
    return gpd.GeoDataFrame({"light_id": range(len(xy))}, geometry=[Point(x, y) for x, y in xy],
                            crs=config.CRS_METRES)


def _grid(counts: pd.DataFrame, n_nodes: int = 4) -> risk_model.MonthlyGrid:
    """The monthly crime grid for the test intersections."""
    return risk_model.monthly_grid(counts, np.arange(n_nodes), risk_model.CRIME_COUNT_COLUMNS)


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------
def test_make_cutoffs_monthly_inclusive() -> None:
    """Cut-offs fall on the 1st of every month, both ends included."""
    cutoffs = risk_model.make_cutoffs(date(2024, 11, 1), date(2025, 2, 1))
    assert cutoffs == [date(2024, 11, 1), date(2024, 12, 1), date(2025, 1, 1), date(2025, 2, 1)]


def test_table_cutoffs_cover_train_to_test_plus_demo() -> None:
    """The table's cut-offs run from the first training cut-off to the demo cut-off."""
    cutoffs = risk_model.table_cutoffs()
    assert cutoffs[0] == config.TRAIN_FIRST_CUTOFF
    assert config.VALIDATION_CUTOFF in cutoffs and config.TEST_CUTOFF in cutoffs
    assert cutoffs[-1] == config.DEMO_CUTOFF


# ---------------------------------------------------------------------------
# Time features and labels
# ---------------------------------------------------------------------------
def test_windows_count_only_months_before_the_cutoff() -> None:
    """Time features count only months before the cut-off, never the cut-off month itself."""
    counts = _counts([(0, "2024-12", 1), (0, "2024-10", 2), (0, "2024-02", 4), (0, "2023-06", 8),
                      (0, "2025-01", 100)])          # the cut-off month itself: never a feature
    G = _row_map()
    neighbours = risk_model.neighbour_matrix(np.array([(X0 + 100 * i, Y0) for i in range(4)]))

    f = risk_model.build_time_features(_grid(counts), date(2025, 1, 1), neighbours)

    assert f["pn_1m"][0] == 1                        # Dec 2024
    assert f["pn_3m"][0] == 3                        # Oct-Dec 2024
    assert f["pn_12m"][0] == 7                       # Jan-Dec 2024
    assert f["pn_36m"][0] == 15                      # + Jun 2023
    assert f["pn_decayed"][0] == pytest.approx(1 + 2 * 0.5 ** (2 / 6) + 4 * 0.5 ** (10 / 6) + 8 * 0.5 ** (18 / 6))
    assert f["neighbour_pn_12m"][1] == 7             # node 1 is 100 m from node 0
    assert f["neighbour_pn_12m"][3] == 0             # node 3 is 300 m away (> 250 m)
    assert f["month_sin"][0] == pytest.approx(0.0) and f["month_cos"][0] == pytest.approx(1.0)
    assert G.number_of_nodes() == len(f["pn_1m"])


def test_crimes_at_or_after_the_cutoff_change_only_the_label() -> None:
    """The leakage test: a crime in the label months must not touch any feature."""
    before = _counts([(0, "2024-06", 1)])
    after = _counts([(0, "2024-06", 1), (0, "2025-01", 5), (2, "2025-03", 1), (1, "2025-09", 9)])
    neighbours = risk_model.neighbour_matrix(np.array([(X0 + 100 * i, Y0) for i in range(4)]))
    cutoff = date(2025, 1, 1)

    f_before = risk_model.build_time_features(_grid(before), cutoff, neighbours)
    f_after = risk_model.build_time_features(_grid(after), cutoff, neighbours)
    for name in f_before:
        np.testing.assert_array_equal(f_before[name], f_after[name], err_msg=name)

    label, n_future = risk_model.build_labels(_grid(after), cutoff)
    assert list(label) == [1, 0, 1, 0]               # Jan and Mar are inside Jan-Mar; Sep is not
    assert list(n_future) == [5, 0, 1, 0]


def test_labels_are_missing_when_the_label_months_pass_the_data_end() -> None:
    """Labels are missing when the 3 label months go past the end of the data."""
    label, n_future = risk_model.build_labels(_grid(_counts([(0, "2025-12", 1)])), config.DEMO_CUTOFF)
    assert np.isnan(label).all() and np.isnan(n_future).all()
    label, _ = risk_model.build_labels(_grid(_counts([(0, "2025-12", 1)])), config.TEST_CUTOFF)
    assert list(label) == [1, 0, 0, 0]               # Oct-Dec 2025 is the last full window


# ---------------------------------------------------------------------------
# Static features
# ---------------------------------------------------------------------------
def test_static_features_from_streets_and_points() -> None:
    """Lighting, street-form and point features are computed per intersection, with duplicate poles counted
    once."""
    G = _row_map()
    G.add_node(4, x=X0, y=Y0 + 100, street_count=1)
    for u, v in [(0, 4), (4, 0)]:
        G.add_edge(u, v, length=100.0, lights_per_100m=0.0, street_type="primary", isolated=1)
    nodes = np.arange(5)
    xy = np.array([(G.nodes[n]["x"], G.nodes[n]["y"]) for n in nodes])
    lights = _lights([(X0 + 10, Y0), (X0 + 10, Y0), (X0 + 30, Y0), (X0 + 500, Y0)])   # first two: one pole

    static = risk_model.build_static_node_features(G, nodes, risk_model.neighbour_matrix(xy), lights).set_index("node_id")

    assert static.loc[0, "lights_50m"] == 2          # duplicate position counted once, far light not counted
    assert static.loc[0, "avg_lights_per_100m"] == pytest.approx(1.0)   # (2*100 + 0*100) / 200
    assert static.loc[0, "min_lights_per_100m"] == 0
    assert static.loc[0, "n_main_roads"] == 1 and static.loc[0, "has_path"] == 1
    assert static.loc[2, "has_path"] == 0
    assert static.loc[0, "intersections_250m"] == 3  # nodes 1 (100 m), 2 (200 m), 4 (100 m); 3 is 300 m
    assert "stops_200m" not in static                # no stops given: left out


def test_training_table_has_every_node_at_every_cutoff() -> None:
    """The training table has one row per intersection per cut-off, and leaves out missing optional groups."""
    inputs = risk_model.Inputs(G=_row_map(), crime_counts=_counts([(0, "2024-06", 1)]), lights=_lights([]))
    cutoffs = [date(2025, 1, 1), date(2025, 2, 1), config.DEMO_CUTOFF]

    table = risk_model.build_training_table(inputs, cutoffs)

    assert len(table) == 4 * 3
    assert table.groupby("cutoff")["node_id"].nunique().eq(4).all()
    assert "calls_night_citizen_3m" not in table      # no calls given: group left out
    assert set(risk_model.available_groups(table)) == {
        "history", "activity", "neighbours", "lighting", "street_form", "season"}
    assert table.loc[table["cutoff"] == pd.Timestamp(config.DEMO_CUTOFF), "label"].isna().all()


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def _table_for(cutoffs: list[date], n_nodes: int = 2) -> pd.DataFrame:
    """A minimal table with one row per node per cut-off."""
    return pd.DataFrame({
        "node_id": np.tile(np.arange(n_nodes), len(cutoffs)),
        "cutoff": np.repeat(pd.to_datetime(cutoffs), n_nodes),
        "label": 0.0,
    })


def test_split_by_cutoff_and_labelled_before() -> None:
    """Rows split into train, validation and test by cut-off; labelled_before keeps rows whose labels end
    in time."""
    table = _table_for(risk_model.make_cutoffs(config.TRAIN_FIRST_CUTOFF, config.TEST_CUTOFF))

    train, validation, test = risk_model.split_by_cutoff(table)
    assert train["cutoff"].max() == pd.Timestamp(config.TRAIN_LAST_CUTOFF)
    assert set(validation["cutoff"]) == {pd.Timestamp(config.VALIDATION_CUTOFF)}
    assert set(test["cutoff"]) == {pd.Timestamp(config.TEST_CUTOFF)}

    refit = risk_model.labelled_before(table, config.TEST_CUTOFF)
    assert refit["cutoff"].max() == pd.Timestamp(2025, 7, 1)    # labels Jul-Sep end before Oct 1


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------
def test_pai_simple_case() -> None:
    """PAI = share of crimes in the top 5% divided by 0.05."""
    scores = np.arange(100, 0, -1.0)                 # row 0 riskiest
    n_future = np.zeros(100)
    n_future[:5] = 1                                 # all crimes in the top 5
    n_future[50] = 5
    assert risk_model.pai_at(scores, n_future, 0.05) == pytest.approx((5 / 10) / 0.05)


def test_pai_splits_tied_scores_fairly() -> None:
    """Tied scores at the 5% line count in proportion, like a random tie-break."""
    # 10 rows all tied, top 5% = half a row: expect the average over random tie-breaks
    scores = np.zeros(10)
    n_future = np.array([2.0] + [0.0] * 9)
    assert risk_model.pai_at(scores, n_future, 0.05) == pytest.approx(1.0)   # tied = random


def test_evaluate_scores_and_bootstrap() -> None:
    """A good score beats noise on AUC, and its bootstrap range is entirely above noise."""
    rng = np.random.default_rng(0)
    labels = rng.random(2000) < 0.1
    good = labels + rng.normal(0, 0.5, 2000)
    noise = rng.normal(0, 1, 2000)

    scores = risk_model.evaluate_scores(labels, good, labels.astype(float), scores_are_probabilities=False)
    assert scores["auc"] > 0.8 and "brier" not in scores

    ranges = risk_model.bootstrap_ci(labels, labels.astype(float), {"good": good, "noise": noise},
                                     n_resamples=100, reference="noise").set_index(["scores", "metric"])
    assert (ranges["low"] <= ranges["value"]).all() and (ranges["value"] <= ranges["high"]).all()
    assert ranges.loc[("good minus noise", "auc"), "low"] > 0


def test_platt_calibration_fixes_inflated_probabilities() -> None:
    """Platt scaling turns inflated probabilities into ones that pass the calibration check."""
    rng = np.random.default_rng(1)
    true_p = rng.uniform(0.01, 0.2, 20000)
    labels = rng.random(20000) < true_p
    inflated = 1 / (1 + np.exp(-(np.log(true_p / (1 - true_p)) + 2)))    # what class weighting does

    assert not risk_model.calibration_check(labels, inflated)["passes"]
    calibrated = risk_model.PlattCalibrator.fit(inflated, labels)(inflated)
    check = risk_model.calibration_check(labels, calibrated)
    assert check["passes"] and check["ratio"] == pytest.approx(1.0, abs=0.05)
    assert np.array_equal(np.argsort(calibrated), np.argsort(inflated))   # order kept


# ---------------------------------------------------------------------------
# Health-check rules
# ---------------------------------------------------------------------------
def test_suspect_leakage_compares_with_the_best_single_feature() -> None:
    """Leakage is suspected only when the model removes most of the error left by the best feature."""
    # best single 0.956 leaves error 0.044; share 0.2 -> suspect if model error < 0.0088 (AUC > 0.9912)
    assert not risk_model.suspect_leakage(0.987, 0.956, error_share=0.2)
    assert risk_model.suspect_leakage(0.995, 0.956, error_share=0.2)
    assert not risk_model.suspect_leakage(0.80, 0.70, error_share=0.2)     # big gain on a hard problem is fine
    assert risk_model.suspect_leakage(0.999, 0.70, error_share=0.2)        # near-perfect = suspect


def test_single_feature_aucs_take_either_direction() -> None:
    """A feature that ranks backwards still counts as AUC 1; a constant one is 0.5."""
    table = pd.DataFrame({"label": [0, 0, 1, 1], "up": [1, 2, 3, 4], "down": [4, 3, 2, 1], "flat": [5, 5, 5, 5]})
    singles = risk_model.single_feature_aucs(table, ["flat", "down", "up"]).set_index("feature")["auc"]
    assert singles["up"] == 1.0 and singles["down"] == 1.0 and singles["flat"] == 0.5


def test_active_rows_and_active_scores() -> None:
    """Rows are active only with past crime or calls, and active-row AUC ignores quiet corners."""
    table = pd.DataFrame({"pn_12m": [0, 0, 2, 0, 1], "all_12m": [0, 3, 0, 0, 1], "lights_50m": [9, 0, 0, 9, 0]})
    active = risk_model.active_rows(table)
    assert list(active) == [False, True, True, False, True]          # lighting doesn't make a row active

    labels = np.array([0, 0, 1, 0, 1])
    scores = risk_model.evaluate_scores(labels, np.array([0.9, 0.1, 0.8, 0.0, 0.7]), labels.astype(float),
                                        scores_are_probabilities=False, active=active)
    assert scores["auc_active"] == 1.0 and scores["auc"] < 1.0       # the quiet-corner row ranked badly


def test_shuffled_label_check_needs_a_clear_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real model must beat every shuffled-label run by at least the minimum gap."""
    aucs = iter([0.17, 0.20, 0.19])
    monkeypatch.setattr(risk_model, "shuffled_label_auc", lambda *args: next(aucs))
    check = risk_model.shuffled_label_check(None, None, None, [], real_auc=0.987, seeds=(1, 2, 3), min_gap=0.2)
    assert check["passes"] and check["gap"] == pytest.approx(0.787)

    monkeypatch.setattr(risk_model, "shuffled_label_auc", lambda *args: 0.85)
    assert not risk_model.shuffled_label_check(None, None, None, [], real_auc=0.90, seeds=(1,), min_gap=0.2)["passes"]


# ---------------------------------------------------------------------------
# Models, prediction, the whole run
# ---------------------------------------------------------------------------
def _synthetic_table(n_nodes: int = 300, cutoffs: list[date] | None = None, seed: int = 0) -> pd.DataFrame:
    """A training table where pn_12m really predicts the label."""
    rng = np.random.default_rng(seed)
    cutoffs = cutoffs or [date(2025, 1, 1), date(2025, 4, 1)]
    hot = rng.random(n_nodes) < 0.2
    frames = []
    for cutoff in cutoffs:
        frame = pd.DataFrame({"node_id": np.arange(n_nodes), "cutoff": pd.Timestamp(cutoff)})
        for column in risk_model.all_features():
            frame[column] = rng.random(n_nodes).astype(np.float32)
        frame["pn_12m"] = (hot * rng.poisson(3, n_nodes)).astype(np.float32)
        frame["has_path"] = (rng.random(n_nodes) < 0.3).astype(np.float32)
        frame["label"] = (rng.random(n_nodes) < np.where(hot, 0.6, 0.05)).astype(np.float32)
        frame["n_future"] = frame["label"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("spec", [risk_model.ModelSpec("logistic", {"C": 1.0}),
                                  risk_model.ModelSpec("boosting", {"max_iter": 30, "min_samples_leaf": 20})])
def test_models_learn_the_signal(spec: risk_model.ModelSpec) -> None:
    """Each candidate model learns a planted signal well above chance."""
    train = _synthetic_table(seed=0)
    validation = _synthetic_table(seed=1, cutoffs=[date(2025, 7, 1)])
    features = risk_model.all_features()

    estimator = risk_model.fit(spec, train, features)
    p = risk_model.predict_proba(estimator, validation, features)

    assert risk_model.evaluate_scores(validation["label"], p, validation["n_future"])["auc"] > 0.75


def test_predict_node_risk_covers_every_node_and_averages_one() -> None:
    """Risk is predicted for every intersection, and risk_score averages 1."""
    G = nx.MultiDiGraph(crs=config.CRS_METRES)
    G.add_nodes_from(range(300))
    table = _synthetic_table()
    features = risk_model.all_features()
    spec = risk_model.ModelSpec("logistic", {"C": 1.0})
    model = risk_model.RiskModel(spec, features, risk_model.fit(spec, table, features),
                                 risk_model.PlattCalibrator(), "test", "map")
    rows = risk_model.rows_at(table, date(2025, 4, 1))

    risk = risk_model.predict_node_risk(model, rows, G)
    assert len(risk) == 300 and risk["risk_score"].mean() == pytest.approx(1.0)
    assert risk["probability"].between(0, 1).all()
    with pytest.raises(ValueError, match="one row per intersection"):
        risk_model.predict_node_risk(model, rows.iloc[:-1], G)
    with pytest.raises(ValueError, match="one cut-off"):
        risk_model.predict_node_risk(model, table, G)


def _fake_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int = 0) -> nx.MultiDiGraph:
    """A 30 x 10 street grid with hot corners, saved like Phase 2 would, and
    every config path pointed at tmp_path."""
    for name in ("STREET_GRAPH_EVAL", "CRIME_COUNTS_MONTHLY", "CALL_COUNTS_MONTHLY", "LIGHTS_CLEAN",
                 "STOPS_CLEAN", "VENUES_CLEAN", "TRAINING_TABLE", "MODEL_FILE", "NODE_RISK_EVAL",
                 "NODE_RISK_DEMO", "EXPERIMENT_LOG", "MODEL_SCORES", "ABLATION_RESULTS",
                 "SINGLE_FEATURE_AUC", "HEALTH_CHECKS", "CALIBRATION_TABLE", "TEST_SCORES",
                 "DECISION_GATE_CHECK1"):
        suffix = {"STREET_GRAPH_EVAL": ".graphml", "MODEL_FILE": ".joblib"}.get(
            name, ".csv" if name in ("EXPERIMENT_LOG", "MODEL_SCORES", "ABLATION_RESULTS", "CALIBRATION_TABLE",
                                     "TEST_SCORES", "DECISION_GATE_CHECK1", "SINGLE_FEATURE_AUC",
                                     "HEALTH_CHECKS") else ".parquet")
        monkeypatch.setattr(config, name, tmp_path / f"{name.lower()}{suffix}")
    monkeypatch.setattr(config, "LOGISTIC_C_GRID", (1.0,))
    monkeypatch.setattr(config, "BOOSTING_GRID", ({"max_iter": 20, "min_samples_leaf": 50},))
    monkeypatch.setattr(config, "BOOTSTRAP_RESAMPLES", 50)

    G = nx.MultiDiGraph(crs=config.CRS_METRES)
    width, height = 30, 10
    node = lambda i, j: i * height + j      # noqa: E731
    for i in range(width):
        for j in range(height):
            G.add_node(node(i, j), x=X0 + 150 * i, y=Y0 + 150 * j, street_count=4)
    for i in range(width):
        for j in range(height):
            for di, dj in [(1, 0), (0, 1)]:
                if i + di < width and j + dj < height:
                    for u, v in [(node(i, j), node(i + di, j + dj)), (node(i + di, j + dj), node(i, j))]:
                        G.add_edge(u, v, length=150.0, lights_per_100m=float((i + j) % 4),
                                   street_type="primary" if j == 0 else "residential", isolated=int(i % 7 == 0))
    G.graph["map_id"] = street_graph.map_id(G)
    street_graph.save_graph(G, config.STREET_GRAPH_EVAL)

    rng = np.random.default_rng(seed)
    hot_rate = np.where(rng.random(G.number_of_nodes()) < 0.15, 0.5, 0.01)
    months = pd.date_range("2018-01-01", "2025-12-01", freq="MS")
    counts = [(n, m, k) for n in G.nodes for m, k in zip(months, rng.poisson(hot_rate[n], len(months))) if k]
    frame = pd.DataFrame(counts, columns=["node_id", "month", "n_person_night"])
    for column in ("n_all", "n_property", "n_mischief", "n_theft"):
        frame[column] = frame["n_person_night"]
    street_graph.save_node_table(frame, config.CRIME_COUNTS_MONTHLY, G)
    _lights([(X0 + 150 * i + 5, Y0) for i in range(width)]).to_parquet(config.LIGHTS_CLEAN)
    return G


def test_run_end_to_end_and_test_only_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 3 runs end to end on fake data, and the test cut-off can be scored only once."""
    G = _fake_inputs(tmp_path, monkeypatch)

    with pytest.warns(UserWarning, match="not found"):          # calls, stops, venues are optional
        summary = risk_model.run(final_test=True)

    assert summary["validation"]["auc"] > 0.7                     # hot corners are learnable
    assert summary["shuffled_label_check"]["passes"]                # real model far above shuffled runs
    assert len(summary["shuffled_label_check"]["shuffled_aucs"]) == len(config.SHUFFLED_SEEDS)
    assert not summary["suspect_leakage"]
    assert summary["validation_active_corners"]["auc_active"] > 0.5
    assert pd.read_csv(config.HEALTH_CHECKS)["passes"].all()
    for name in ("NODE_RISK_EVAL", "NODE_RISK_DEMO"):
        risk = street_graph.read_node_table(getattr(config, name), G)      # stamped with the map ID
        assert set(risk["node_id"]) == set(G.nodes)
        assert risk["risk_score"].mean() == pytest.approx(1.0)
    models = risk_model.load_model()
    assert set(models) == {"eval", "demo"} and models["eval"].map_id == G.graph["map_id"]
    assert "2025-07-01" in models["eval"].trained_on and "2025-10-01" in models["demo"].trained_on
    for name in ("TEST_SCORES", "DECISION_GATE_CHECK1", "ABLATION_RESULTS", "MODEL_SCORES", "EXPERIMENT_LOG",
                 "SINGLE_FEATURE_AUC", "HEALTH_CHECKS"):
        assert getattr(config, name).exists(), name
    log = pd.read_csv(config.EXPERIMENT_LOG)
    assert (log["stage"] == "TEST").sum() == 1

    with pytest.raises(RuntimeError, match="scored ONCE"):
        risk_model.run(final_test=True)

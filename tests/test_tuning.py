"""Tests for weight tuning: practice trips never overlap the Phase 6 trips,
and the picking rule chooses correctly on a made-up table.

Run:  pytest tests/test_tuning.py
"""

from __future__ import annotations

import math

import networkx as nx
import pandas as pd
import pytest

from saferoutes import config, evaluation, tuning
from saferoutes.routing import Weights


@pytest.fixture
def grid_map() -> nx.MultiDiGraph:
    """A 12 x 12 grid of intersections, 100 m apart, all connected."""
    G = nx.MultiDiGraph()
    for i in range(12):
        for j in range(12):
            G.add_node(i * 12 + j, x=i * 100.0, y=j * 100.0)
    for i in range(12):
        for j in range(12):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < 12 and j + dj < 12:
                    u, v = i * 12 + j, (i + di) * 12 + (j + dj)
                    G.add_edge(u, v, length=100.0)
                    G.add_edge(v, u, length=100.0)
    return G


def test_sample_trips_same_seed_same_trips(grid_map: nx.MultiDiGraph) -> None:
    """The same seed gives the same trips; a different seed gives different ones."""
    a = evaluation.sample_trips(grid_map, 20, seed=1)
    b = evaluation.sample_trips(grid_map, 20, seed=1)
    assert a == b
    assert evaluation.sample_trips(grid_map, 20, seed=2) != a


def test_sample_trips_respect_distance_and_never_repeat(grid_map: nx.MultiDiGraph) -> None:
    """Trips respect the distance limits and never repeat a pair."""
    trips = evaluation.sample_trips(grid_map, 30, min_m=500, max_m=1000, seed=3)
    pairs = set()
    for t in trips:
        a, b = grid_map.nodes[t.source], grid_map.nodes[t.target]
        assert 500 <= math.dist((a["x"], a["y"]), (b["x"], b["y"])) <= 1000
        assert (t.source, t.target) not in pairs and (t.target, t.source) not in pairs
        pairs.add((t.source, t.target))


def test_practice_trips_never_overlap_phase6(grid_map: nx.MultiDiGraph) -> None:
    """Practice trips never include a Phase 6 trip, in either direction."""
    test = {(t.source, t.target) for t in evaluation.sample_trips(grid_map, config.EVAL_N_TRIPS,
                                                                  seed=config.RANDOM_SEED)}
    practice = tuning.practice_trips(grid_map, n=100)
    for t in practice:
        assert (t.source, t.target) not in test and (t.target, t.source) not in test


def test_weight_grid_has_every_combination() -> None:
    """weight_grid makes every combination of the given values."""
    grid = tuning.weight_grid({"crime": (0.0, 0.1), "dark": (0.5,), "isolated": (0.25, 1.0)})
    assert len(grid) == 4
    assert Weights(crime=0.1, dark=0.5, isolated=1.0) in grid


def _row(c, d, i, route, within, gain):
    """One tuning-table row with the same value for every cut."""
    return {"w_crime": c, "w_dark": d, "w_isolated": i, "route": route, "within_detour": within,
            "median_extra_pct": 5.0, "dark_cut": gain, "isolated_cut": gain,
            "past_crime_cut": gain, "safety_gain": gain}


def test_pick_weights_rule() -> None:
    """pick_weights keeps combinations that pass the detour rule for both routes, then the best gain, then
    smaller weights."""
    table = pd.DataFrame([
        # strongest: big gain but Route 3 detours too often -> fails
        _row(0.1, 1.0, 1.0, "counts", 0.95, 0.60), _row(0.1, 1.0, 1.0, "model", 0.80, 0.60),
        # passes, best gain -> chosen
        _row(0.03, 0.5, 0.5, "counts", 0.92, 0.40), _row(0.03, 0.5, 0.5, "model", 0.91, 0.38),
        # passes, same average gain but bigger weights -> loses the tie
        _row(0.05, 0.5, 0.5, "counts", 0.93, 0.39), _row(0.05, 0.5, 0.5, "model", 0.93, 0.39),
        # passes, smaller gain
        _row(0.01, 0.25, 0.25, "counts", 1.0, 0.10), _row(0.01, 0.25, 0.25, "model", 1.0, 0.10),
    ])
    chosen, ranked = tuning.pick_weights(table, min_share=0.9)
    assert chosen == Weights(crime=0.03, dark=0.5, isolated=0.5)
    assert ranked["chosen"].sum() == 1
    failing = ranked[(ranked["w_crime"] == 0.1)]
    assert not failing["passes"].iloc[0]


def test_pick_weights_none_pass() -> None:
    """pick_weights raises when no combination passes the detour rule."""
    table = pd.DataFrame([_row(0.1, 1.0, 1.0, "counts", 0.5, 0.6), _row(0.1, 1.0, 1.0, "model", 0.5, 0.6)])
    with pytest.raises(ValueError, match="detour limit"):
        tuning.pick_weights(table, min_share=0.9)


def test_tuning_table_on_a_small_map(grid_map: nx.MultiDiGraph) -> None:
    """tuning_table measures every combination, and stronger weights avoid the dark, risky streets."""
    # One dark, crime-heavy column of streets: the safer routes should avoid some of it.
    for u, v, data in grid_map.edges(data=True):
        hot = grid_map.nodes[u]["x"] == 500 or grid_map.nodes[v]["x"] == 500
        data.update(darkness=1.0 if hot else 0.0, isolated=0, crime_score=5.0 if hot else 0.0,
                    model_risk_score=5.0 if hot else 0.0, past_crimes=1.0 if hot else 0.0,
                    lights_per_100m=0.0 if hot else 5.0)
    trips = evaluation.sample_trips(grid_map, 10, min_m=300, max_m=900, seed=5)
    table = tuning.tuning_table(grid_map, trips, [Weights(crime=0.0, dark=0.0, isolated=0.0),
                                                  Weights(crime=0.5, dark=1.0, isolated=0.5)], progress=False)
    assert set(table["route"]) == {"counts", "model"} and len(table) == 4
    no_penalty = table[table["w_crime"] == 0.0]
    assert no_penalty["safety_gain"].tolist() == pytest.approx([0.0, 0.0])   # same as shortest
    strong = table[table["w_crime"] == 0.5]
    assert (strong["past_crime_cut"] > 0).all()                         # avoids the hot column


def _preset_row(c, d, i, route, within, dark, iso, past):
    """One preset tuning row with separate dark, isolation and past-crime cuts."""
    return {"w_crime": c, "w_dark": d, "w_isolated": i, "route": route, "within_detour": within,
            "median_extra_pct": 5.0, "dark_cut": dark, "isolated_cut": iso, "past_crime_cut": past,
            "safety_gain": (dark + iso + past) / 3}


def test_pick_preset_fewest_incidents_uses_past_crimes_only() -> None:
    """Fewest incidents is judged only on past crimes, for one crime source at a time."""
    table = pd.DataFrame([
        _preset_row(5.0, 0, 0, "counts", 0.70, 0.0, 0.0, 0.90),   # too many long detours
        _preset_row(2.0, 0, 0, "counts", 0.91, 0.0, 0.0, 0.80),   # best that passes -> chosen
        _preset_row(1.0, 0, 0, "counts", 0.95, 0.9, 0.9, 0.70),   # better light, but ignored
        _preset_row(1.0, 0, 0, "model", 0.95, 0.0, 0.0, 0.75),    # other source, not looked at
    ])
    chosen, ranked = tuning.pick_preset(table, "fewest_incidents", "counts", min_share=0.9)
    assert chosen == Weights(crime=2.0, dark=0.0, isolated=0.0)
    assert set(ranked["route"]) == {"counts"} and ranked["chosen"].sum() == 1


def test_pick_preset_best_lit_uses_dark_and_isolation() -> None:
    """Best lit is judged on darkness and isolation, not crime."""
    table = pd.DataFrame([
        _preset_row(0.05, 2.0, 2.0, "model", 0.92, 0.80, 0.90, 0.0),   # best light+isolation -> chosen
        _preset_row(0.1, 1.0, 1.0, "model", 0.95, 0.60, 0.70, 0.9),    # more crime avoided, ignored
    ])
    chosen, _ = tuning.pick_preset(table, "best_lit", "model", min_share=0.9)
    assert chosen == Weights(crime=0.05, dark=2.0, isolated=2.0)


def test_pick_preset_none_pass() -> None:
    """pick_preset raises when no combination passes the detour rule."""
    table = pd.DataFrame([_preset_row(5.0, 0, 0, "counts", 0.5, 0, 0, 0.9)])
    with pytest.raises(ValueError, match="detour"):
        tuning.pick_preset(table, "fewest_incidents", "counts", min_share=0.9)

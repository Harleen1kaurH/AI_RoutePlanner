"""Tests for evaluation.py (Phase 6) and the Phase 4 checks, on tiny hand-made data.

Run:  pytest tests/test_evaluation.py
"""

from __future__ import annotations

import geopandas as gpd
import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import Point

from saferoutes import config, evaluation, routing
from saferoutes.evaluation import Trip
from saferoutes.routing import Weights

W = Weights(crime=0.5, dark=0.5, isolated=0.5)


def _street(length: float, crime: float, lit: float = 5.0, isolated: int = 0) -> dict[str, float]:
    """Street attributes for the test maps; both crime scores and past_crimes get the same value."""
    return {"length": length, "darkness": 0.0, "isolated": isolated, "crime_score": crime,
            "model_risk_score": crime, "past_crimes": crime, "lights_per_100m": lit}


@pytest.fixture
def tiny_map() -> nx.MultiDiGraph:
    """A(0,0) - B(100,0) - D(200,0) on top (risky); A - C(100,-100) - D below (safe)."""
    G = nx.MultiDiGraph(crs=config.CRS_METRES)
    for node, (x, y) in {"A": (0, 0), "B": (100, 0), "C": (100, -100), "D": (200, 0)}.items():
        G.add_node(node, x=x, y=y)
    for u, v, attrs in [("A", "B", _street(100, 5.0, lit=0.0)), ("B", "D", _street(100, 5.0, lit=0.0)),
                        ("A", "C", _street(142, 0.0)), ("C", "D", _street(142, 0.0))]:
        G.add_edge(u, v, **attrs)
        G.add_edge(v, u, **attrs)
    return G


def _crimes(rows: list[tuple[str, bool, bool, float, float]]) -> gpd.GeoDataFrame:
    """A small crime table in metres from (date, is_person, is_night, x, y) rows."""
    return gpd.GeoDataFrame(
        {"occurred_date": pd.to_datetime([r[0] for r in rows]),
         "is_person": [r[1] for r in rows], "is_night": [r[2] for r in rows]},
        geometry=[Point(r[3], r[4]) for r in rows], crs=config.CRS_METRES)


def test_crimes_in_test_period_keeps_only_the_answer_key() -> None:
    """Only night crimes against the person from Oct-Dec 2025 are kept."""
    crimes = _crimes([
        ("2025-11-14", True, True, 0, 0),     # kept
        ("2025-12-31", True, True, 0, 0),     # kept (last day)
        ("2025-09-30", True, True, 0, 0),     # before the test period
        ("2026-01-01", True, True, 0, 0),     # after
        ("2025-11-14", False, True, 0, 0),    # not against the person
        ("2025-11-14", True, False, 0, 0),    # daytime (or time unknown)
    ])
    kept = evaluation.crimes_in_test_period(crimes)
    assert len(kept) == 2


def test_route_measures_counts_each_nearby_crime_once(tiny_map: nx.MultiDiGraph) -> None:
    """A crime within 50 m of the route is counted once, even when near two of its streets."""
    route = routing.shortest_route(tiny_map, "A", "D")              # the top: A - B - D
    crimes = _crimes([
        ("2025-11-01", True, True, 100, 10),   # 10 m from B: near BOTH top streets -> counted once
        ("2025-11-01", True, True, 50, -40),   # 40 m from A-B -> counted
        ("2025-11-01", True, True, 150, 60),   # 60 m away -> not counted
        ("2025-11-01", True, True, 100, -100), # at C, on the bottom route -> not counted
    ])
    m = evaluation.route_measures(tiny_map, route, crimes)
    assert m["crimes_passed"] == 2
    assert m["length_m"] == pytest.approx(200)
    assert m["pct_lit"] == pytest.approx(0)


def test_evaluate_trips_and_summary(tiny_map: nx.MultiDiGraph) -> None:
    """Every trip gets three routes, and the summary lists them in order with the right crime counts."""
    crimes = _crimes([("2025-11-01", True, True, 100, 5)])           # on the top route only
    results = evaluation.evaluate_trips(tiny_map, [Trip(0, "A", "D")], crimes, W)
    assert len(results) == 3
    by_route = results.set_index("risk_source")
    assert by_route.loc["none", "crimes_passed"] == 1
    assert by_route.loc["counts", "crimes_passed"] == 0               # takes the bottom
    assert by_route.loc["counts", "extra_pct"] == pytest.approx(42)   # 284 m vs 200 m
    summary = evaluation.summarize(results)
    assert list(summary["risk_source"]) == ["none", "counts", "model"]
    assert summary.set_index("risk_source").loc["none", "crimes_per_km"] == pytest.approx(5)


def _results(route2: list[int], route3: list[int], extra2: float = 7.0, extra3: float = 7.0) -> pd.DataFrame:
    """Per-trip results for Routes 2 and 3 with the given crime counts and extra distances."""
    rows = []
    for t, (c2, c3) in enumerate(zip(route2, route3)):
        rows += [{"trip_id": t, "risk_source": "counts", "crimes_passed": c2, "extra_pct": extra2},
                 {"trip_id": t, "risk_source": "model", "crimes_passed": c3, "extra_pct": extra3}]
    return pd.DataFrame(rows)


def test_gate_check2_passes_when_clearly_fewer_for_same_distance() -> None:
    """Check 2 passes when Route 3 passes clearly fewer crimes for the same extra distance."""
    check = evaluation.gate_check2(_results([2] * 100, [1] * 100))
    assert check["difference_3_minus_2"] == -100 and check["difference_high"] < 0
    assert check["fewer_crimes"] and check["same_extra_distance"] and check["check2_passes"]


def test_gate_check2_fails_on_a_lucky_small_gap() -> None:
    """One crime fewer in total is within chance, so Check 2 fails."""
    # 1 fewer crime in total over 100 trips: could easily be chance.
    route2 = [0] * 98 + [1, 1]
    route3 = [0] * 98 + [1, 0]
    check = evaluation.gate_check2(_results(route2, route3))
    assert check["difference_3_minus_2"] == -1
    assert not check["fewer_crimes"] and not check["check2_passes"]


def test_gate_check2_fails_when_route3_walks_much_further() -> None:
    """Fewer crimes but much more walking fails Check 2."""
    check = evaluation.gate_check2(_results([2] * 100, [1] * 100, extra2=7.0, extra3=12.0))
    assert check["fewer_crimes"] and not check["same_extra_distance"] and not check["check2_passes"]


def test_decision_gate() -> None:
    """Route 3 is the main safer route only if both checks pass; Check 1 missing means not final."""
    passed, failed = {"check2_passes": True}, {"check2_passes": False}
    assert evaluation.decision_gate(True, passed)["main_safer_route"] == "3 Safer (ML)"
    assert evaluation.decision_gate(True, failed)["main_safer_route"] == "2 Safer (counts)"
    assert evaluation.decision_gate(False, passed)["main_safer_route"] == "2 Safer (counts)"
    assert evaluation.decision_gate(None, passed)["final"] is False


def test_astar_matches_dijkstra_on_every_route(tiny_map: nx.MultiDiGraph) -> None:
    """check_astar_matches_dijkstra checks all three routes of every trip."""
    check = evaluation.check_astar_matches_dijkstra(tiny_map, [Trip(0, "A", "D"), Trip(1, "B", "C")], W)
    assert len(check) == 6 and check["match"].all()


# ---------------------------------------------------------------------------
# User presets
# ---------------------------------------------------------------------------
def _preset_results(counts: list[int], model: list[int], extra_c: float = 5.0, extra_m: float = 5.0) -> pd.DataFrame:
    """Per-trip results of the fewest-incidents path for both crime sources."""
    rows = []
    for t, (c, m) in enumerate(zip(counts, model)):
        rows += [{"trip_id": t, "preset": "fewest_incidents", "crime_source": "counts",
                  "crimes_passed": c, "extra_pct": extra_c},
                 {"trip_id": t, "preset": "fewest_incidents", "crime_source": "model",
                  "crimes_passed": m, "extra_pct": extra_m}]
    return pd.DataFrame(rows)


def test_decide_crime_source_model_clearly_better() -> None:
    """The ML source wins when its range of extra crimes is entirely below 0."""
    d = evaluation.decide_crime_source(_preset_results([2] * 100, [1] * 100))
    assert d["chosen_source"] == "model" and d["difference_high"] < 0


def test_decide_crime_source_counts_clearly_better() -> None:
    """Counts win when the ML source passes clearly more crimes."""
    d = evaluation.decide_crime_source(_preset_results([1] * 100, [2] * 100))
    assert d["chosen_source"] == "counts" and d["difference_low"] > 0


def test_decide_crime_source_no_clear_difference_picks_counts() -> None:
    """No clear difference picks counts, the simpler source."""
    d = evaluation.decide_crime_source(_preset_results([0] * 98 + [1, 1], [0] * 98 + [1, 0]))
    assert d["chosen_source"] == "counts" and "no clear difference" in d["reason"]


def test_decide_crime_source_detour_limit_falls_back() -> None:
    """A winner over the detour limit falls back to the other source, or to none."""
    d = evaluation.decide_crime_source(_preset_results([2] * 100, [1] * 100, extra_c=5.0, extra_m=30.0))
    assert d["chosen_source"] == "counts" and "detour limit" in d["reason"]
    d = evaluation.decide_crime_source(_preset_results([2] * 100, [1] * 100, extra_c=30.0, extra_m=30.0))
    assert d["chosen_source"] == "none"


def test_evaluate_presets_builds_every_path(tiny_map: nx.MultiDiGraph, monkeypatch: pytest.MonkeyPatch) -> None:
    """evaluate_presets builds every user path for every trip and counts their crimes."""
    weights = {(p, s): {"crime": 0.5, "dark": 0.0, "isolated": 0.0}
               for p in ("fewest_incidents", "best_lit") for s in ("counts", "model")}
    monkeypatch.setattr(config, "PRESET_WEIGHTS", weights)
    crimes = _crimes([("2025-11-01", True, True, 100, 5)])          # on the top (shortest) route
    results = evaluation.evaluate_presets(tiny_map, [Trip(0, "A", "D")], crimes)
    assert list(results["path"]) == [p for p, _, _ in evaluation.PRESET_PATHS]
    by_path = results.set_index("path")
    assert by_path.loc["shortest", "crimes_passed"] == 1
    assert by_path.loc["fewest_incidents/counts", "crimes_passed"] == 0
    summary = evaluation.summarize_presets(results)
    assert list(summary["path"])[0] == "shortest"

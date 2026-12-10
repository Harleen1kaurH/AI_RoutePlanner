"""Tests for routing.py on a tiny hand-made map.

Run:  pytest

Weights are given explicitly (W below) so the tests don't change when the
default weights in config.py are tuned.

The tiny map (coordinates in metres):

    A(0,0) ---- B(100,0) ---- D(200,0)       top: short, but dark and risky
      \\                        /
       C(100,-60) -------------              bottom: longer, lit and safe
"""

from __future__ import annotations

import networkx as nx
import pytest

from saferoutes import config, routing
from saferoutes.routing import Weights

W = Weights(crime=0.5, dark=0.5, isolated=0.5)


def _street(length: float, darkness: float, isolated: int, crime: float) -> dict[str, float]:
    """Street attributes for the tiny map; both crime scores get the same value."""
    return {
        "length": length,
        "darkness": darkness,
        "isolated": isolated,
        "crime_score": crime,
        "model_risk_score": crime,
    }


@pytest.fixture
def tiny_map() -> nx.MultiDiGraph:
    """Two routes from A to D: a short dark, risky top (A-B-D) and a longer lit, safe bottom (A-C-D)."""
    G = nx.MultiDiGraph()
    for node, (x, y) in {"A": (0, 0), "B": (100, 0), "C": (100, -60), "D": (200, 0)}.items():
        G.add_node(node, x=x, y=y)
    streets = [
        ("A", "B", _street(100, 1.0, 0, 4.0)),
        ("B", "D", _street(100, 1.0, 1, 4.0)),
        ("A", "C", _street(117, 0.0, 0, 0.4)),
        ("C", "D", _street(117, 0.0, 0, 0.4)),
    ]
    for u, v, attrs in streets:
        G.add_edge(u, v, **attrs)
        G.add_edge(v, u, **attrs)
    return G


def test_edge_cost_formula() -> None:
    """edge_cost follows length * (1 + w_crime*crime + w_dark*darkness + w_isolated*isolated)."""
    edge = _street(100, 1.0, 1, 2.0)
    # 100 * (1 + 0.5*2 + 0.5*1 + 0.5*1) = 300
    assert routing.edge_cost(edge, W, "counts") == pytest.approx(300)
    assert routing.edge_cost(edge, W, "none") == pytest.approx(100)


def test_heuristic_is_straight_line(tiny_map: nx.MultiDiGraph) -> None:
    """The heuristic is the straight-line distance to the goal."""
    assert routing.straight_line_heuristic(tiny_map, "A", "D") == pytest.approx(200)


def test_shortest_route_takes_top(tiny_map: nx.MultiDiGraph) -> None:
    """Route 1 takes the shorter top route."""
    route = routing.shortest_route(tiny_map, "A", "D")
    assert route.nodes == ["A", "B", "D"]
    assert route.length_m == pytest.approx(200)


def test_safer_route_takes_bottom(tiny_map: nx.MultiDiGraph) -> None:
    """Route 2 takes the safer bottom route."""
    route = routing.safer_route_counts(tiny_map, "A", "D", W)
    assert route.nodes == ["A", "C", "D"]


@pytest.mark.parametrize("risk_source", ["none", "counts", "model"])
def test_astar_matches_dijkstra(tiny_map: nx.MultiDiGraph, risk_source: routing.RiskSource) -> None:
    """A* finds the same cost as Dijkstra for every risk source."""
    route = routing.astar(tiny_map, "A", "D", W, risk_source)
    expected = routing.dijkstra_cost(tiny_map, "A", "D", W, risk_source)
    assert route.cost == pytest.approx(expected)


# ---------------------------------------------------------------------------
# More checks
# ---------------------------------------------------------------------------
def test_route_3_uses_the_model_score(tiny_map: nx.MultiDiGraph) -> None:
    """Route 3 follows model_risk_score, not crime_score."""
    # Make the ML say the bottom is risky and the top is fine: Route 3 flips to the top.
    for u, v, data in tiny_map.edges(data=True):
        data["model_risk_score"] = 0.0 if "B" in (u, v) else 10.0
    no_dark = Weights(crime=0.5, dark=0.0, isolated=0.0)
    assert routing.safer_route_model(tiny_map, "A", "D", no_dark).nodes == ["A", "B", "D"]
    assert routing.safer_route_counts(tiny_map, "A", "D", no_dark).nodes == ["A", "C", "D"]


def test_route_3_needs_model_scores(tiny_map: nx.MultiDiGraph) -> None:
    """Route 3 refuses a graph without model_risk_score."""
    for _, _, data in tiny_map.edges(data=True):
        del data["model_risk_score"]
    with pytest.raises(ValueError, match="attach_model_risk"):
        routing.safer_route_model(tiny_map, "A", "D", W)


def test_three_routes(tiny_map: nx.MultiDiGraph) -> None:
    """three_routes returns Routes 1-3 with the expected paths and lengths."""
    routes = routing.three_routes(tiny_map, "A", "D", W)
    assert set(routes) == {"none", "counts", "model"}
    assert routes["none"].nodes == ["A", "B", "D"]
    assert routes["counts"].nodes == ["A", "C", "D"]
    assert routes["counts"].length_m == pytest.approx(234)


def test_cheapest_of_two_parallel_streets_is_used(tiny_map: nx.MultiDiGraph) -> None:
    """With two streets between the same corners, A* uses the cheaper one, like Dijkstra."""
    # A second, safe street from A to B (e.g. a lit sidewalk next to the road).
    tiny_map.add_edge("A", "B", **_street(100, 0.0, 0, 0.0))
    route = routing.astar(tiny_map, "A", "B", W, "counts")
    assert route.cost == pytest.approx(100)                    # not the dark, risky copy (450)
    assert route.cost == pytest.approx(routing.dijkstra_cost(tiny_map, "A", "B", W, "counts"))


def test_same_start_and_end(tiny_map: nx.MultiDiGraph) -> None:
    """A trip to the start itself is an empty route with zero cost."""
    route = routing.astar(tiny_map, "A", "A", W, "counts")
    assert route.nodes == ["A"] and route.length_m == 0 and route.cost == 0


def test_no_route_raises(tiny_map: nx.MultiDiGraph) -> None:
    """An unreachable target raises NetworkXNoPath."""
    tiny_map.add_node("E", x=5000, y=5000)                     # an island
    with pytest.raises(nx.NetworkXNoPath):
        routing.astar(tiny_map, "A", "E", W, "none")


def test_negative_weights_are_refused() -> None:
    """Weights refuses negative values."""
    with pytest.raises(ValueError):
        Weights(crime=-0.1)


def test_nearest_node_at_a_corner(tiny_map: nx.MultiDiGraph) -> None:
    """A point within 15 m of a corner snaps to that corner."""
    node, distance = routing.nearest_node(tiny_map, 103, 4)    # 5 m from B
    assert node == "B" and distance == pytest.approx(5)


def test_nearest_node_mid_street_uses_the_closer_end(tiny_map: nx.MultiDiGraph) -> None:
    """A point mid-street snaps to the nearer end of that street."""
    # 30 m along the A-B street (no corner within 15 m): the closer end is A.
    node, distance = routing.nearest_node(tiny_map, 30, 2)
    assert node == "A" and distance == pytest.approx((30**2 + 2**2) ** 0.5)
    node, _ = routing.nearest_node(tiny_map, 70, 2)            # 70 m along: closer to B
    assert node == "B"


def test_nearest_node_outside_the_map(tiny_map: nx.MultiDiGraph) -> None:
    """A point far from every street raises ValueError."""
    with pytest.raises(ValueError, match="outside"):
        routing.nearest_node(tiny_map, 100, 2_000)


def test_route_stats_and_sentence(tiny_map: nx.MultiDiGraph) -> None:
    """route_stats measures length, lit share, isolation and past crimes, and the sentence reports the
    differences."""
    for u, v, data in tiny_map.edges(data=True):
        top = "B" in (u, v)
        data["lights_per_100m"] = 0.0 if top else config.DARK_THRESHOLD_LIGHTS_PER_100M
        data["past_crimes"] = 2.0 if top else 0.0
    shortest = routing.route_stats(tiny_map, routing.shortest_route(tiny_map, "A", "D"))
    safer_route = routing.safer_route_counts(tiny_map, "A", "D", W)
    safer = routing.route_stats(tiny_map, safer_route, W)

    assert shortest == pytest.approx({"length_m": 200, "pct_lit": 0, "isolated_m": 100, "past_crimes": 4})
    assert safer == pytest.approx({"length_m": 234, "pct_lit": 100, "isolated_m": 0, "past_crimes": 0})
    assert safer_route.stats is safer
    sentence = routing.compare_to_shortest(safer, shortest)
    assert sentence == ("100% more of the path length is lit (0% -> 100%), 100 m less isolated, "
                        "4 fewer past incidents at corners on the way, for 17% more walking (+34 m).")
    # the other direction reads naturally too, never "-637 m less"
    worse_iso = dict(safer, isolated_m=shortest["isolated_m"] + 637, past_crimes=shortest["past_crimes"] + 2)
    text = routing.compare_to_shortest(worse_iso, shortest)
    assert "637 m more isolated" in text and "2 more past incidents" in text
    # a route that is less lit says "less", never "-5% more"
    worse = dict(safer, pct_lit=-5.0 + shortest["pct_lit"])
    assert routing.compare_to_shortest(worse, shortest).startswith("5% less of the path length is lit")


def test_heuristic_stays_safe_when_a_street_is_shorter_than_its_straight_line(tiny_map: nx.MultiDiGraph) -> None:
    """heuristic_factor keeps A* equal to Dijkstra when a street is shorter than its straight line."""
    # After merging corners, a street can be a little shorter than the straight
    # line between its (moved) ends. A* must still match Dijkstra.
    for u, v in [("A", "B"), ("B", "A")]:
        tiny_map.edges[u, v, 0]["length"] = 95.0                   # straight line is 100 m
    assert routing.heuristic_factor(tiny_map) == pytest.approx(0.95)
    assert routing.straight_line_heuristic(tiny_map, "A", "D") == pytest.approx(190)
    for risk_source in ("none", "counts", "model"):
        route = routing.astar(tiny_map, "A", "D", W, risk_source)
        assert route.cost == pytest.approx(routing.dijkstra_cost(tiny_map, "A", "D", W, risk_source))


def test_preset_weights_and_route(tiny_map: nx.MultiDiGraph) -> None:
    """preset_weights returns each preset's weights and refuses unknown presets."""
    w = routing.preset_weights("fewest_incidents", "counts")
    assert w.dark == 0 and w.isolated == 0 and w.crime > 0
    assert routing.preset_route(tiny_map, "A", "D", "fewest_incidents", "counts").nodes == ["A", "C", "D"]
    with pytest.raises(ValueError):
        routing.preset_weights("nonsense", "counts")


def test_user_routes_three_paths(tiny_map: nx.MultiDiGraph) -> None:
    """user_routes returns the three user paths, and describe_user_routes labels and explains them."""
    routes = routing.user_routes(tiny_map, "A", "D", crime_source="model")
    assert list(routes) == ["shortest", "fewest_incidents", "best_lit"]
    assert routes["shortest"].nodes == ["A", "B", "D"]
    assert routes["fewest_incidents"].nodes == ["A", "C", "D"]          # avoids the risky top
    assert routes["fewest_incidents"].risk_source == "model"
    described = routing.describe_user_routes(tiny_map, routes)
    assert described["fewest_incidents"]["label"] == "Fewest past incidents"
    assert described["shortest"]["sentence"].startswith("Shortest: 200 m")
    assert "more walking" in described["best_lit"]["sentence"]


def test_user_routes_falls_back_to_counts_without_ml(tiny_map: nx.MultiDiGraph) -> None:
    """Without ML scores, user_routes warns and uses past counts."""
    for _, _, data in tiny_map.edges(data=True):
        del data["model_risk_score"]
    with pytest.warns(UserWarning, match="past counts"):
        routes = routing.user_routes(tiny_map, "A", "D", crime_source="model")
    assert routes["fewest_incidents"].risk_source == "counts"


def test_add_incident_reroutes(tiny_map: nx.MultiDiGraph) -> None:
    """add_incident raises both crime scores around a corner, and the paths move away from it."""
    tiny_map.graph["crime_score_average"] = 1.0
    for _, _, data in tiny_map.edges(data=True):                        # make the top safe again
        data["crime_score"] = data["model_risk_score"] = 0.0
        data["isolated"] = 0
    assert routing.user_routes(tiny_map, "A", "D")["fewest_incidents"].nodes == ["A", "B", "D"]
    changed = routing.add_incident(tiny_map, "B", count=10)               # 10 incidents at corner B
    assert changed == 4                                                   # A-B, B-A, B-D, D-B
    assert tiny_map.edges["A", "B", 0]["crime_score"] == pytest.approx(5.0)
    assert tiny_map.edges["A", "B", 0]["model_risk_score"] == pytest.approx(5.0)
    assert routing.user_routes(tiny_map, "A", "D")["fewest_incidents"].nodes == ["A", "C", "D"]

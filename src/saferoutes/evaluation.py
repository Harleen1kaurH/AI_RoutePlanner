"""Phase 6: route evaluation on random night trips.

Owner: Data person

Uses only data before config.TEST_CUTOFF to build routes, and real crimes
from the test period (Oct-Dec 2025) to measure them.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import date

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

from shapely import STRtree
from shapely.geometry import LineString, MultiLineString

from saferoutes import config, routing
from saferoutes.routing import Route, Weights


@dataclass(frozen=True)
class Trip:
    """One start/end pair to route between."""

    trip_id: int
    source: int   # node id
    target: int   # node id


def sample_trips(
    G: nx.MultiDiGraph,
    n: int = config.EVAL_N_TRIPS,
    min_m: float = config.TRIP_MIN_M,
    max_m: float = config.TRIP_MAX_M,
    seed: int = config.RANDOM_SEED,
    exclude: set[tuple[int, int]] | None = None,
) -> list[Trip]:
    """Random start/end intersections whose straight-line distance is
    between min_m and max_m. Same seed -> same trips every time.

    Intersections are taken in sorted order before sampling, so the trips
    don't depend on the order the graph was loaded in. A pair (in either
    direction) is never used twice, and pairs in `exclude` are skipped: weight
    tuning uses this to keep its practice trips apart from the Phase 6 trips.
    """
    nodes = sorted(G.nodes)
    xy = np.array([(G.nodes[n]["x"], G.nodes[n]["y"]) for n in nodes])
    rng = random.Random(seed)
    used = set(exclude or ())
    trips: list[Trip] = []
    for _ in range(1_000_000):                      # plenty; stops long before this
        if len(trips) == n:
            return trips
        i, j = rng.sample(range(len(nodes)), 2)
        pair = (nodes[i], nodes[j])
        if pair in used or pair[::-1] in used:
            continue
        if min_m <= math.dist(xy[i], xy[j]) <= max_m:
            used.add(pair)
            trips.append(Trip(trip_id=len(trips), source=pair[0], target=pair[1]))
    raise ValueError(f"Found only {len(trips)} of {n} trips {min_m:g}-{max_m:g} m apart.")


def crimes_in_test_period(
    crime_clean: gpd.GeoDataFrame,
    start: date = config.TEST_CUTOFF,
    months: int = config.LABEL_MONTHS,
) -> gpd.GeoDataFrame:
    """Night-time crimes against the person in the test period only: the
    answer key the routes are graded on.

    Keeps crimes that occurred from `start` up to (not including) `months`
    later (Oct 1 - Dec 31, 2025 by default), are against the person, and are
    night (6 pm - 6 am; hour 0 means "time unknown" and is never night, the
    same rule as the ML label). The routes never saw these crimes: they were
    built with data from before config.TEST_CUTOFF.
    """
    begin = pd.Timestamp(start)
    end = begin + pd.DateOffset(months=months)
    keep = (
        (crime_clean["occurred_date"] >= begin)
        & (crime_clean["occurred_date"] < end)
        & crime_clean["is_person"]
        & crime_clean["is_night"]
    )
    return crime_clean.loc[keep].reset_index(drop=True)


def route_line(G: nx.MultiDiGraph, route: Route, weights: Weights = Weights()):
    """The route drawn as lines along its streets (a MultiLineString in metres).

    For each step it uses the street A* used: the cheapest of any parallel
    streets for that route's cost. A street without a stored shape is a
    straight line between its two ends.
    """
    pieces = []
    for u, v in zip(route.nodes[:-1], route.nodes[1:]):
        edge = min(G[u][v].values(), key=lambda e: routing.edge_cost(e, weights, route.risk_source))
        line = edge.get("geometry")
        if line is None:
            line = LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
        pieces.append(line)
    return MultiLineString(pieces)


def route_measures(
    G: nx.MultiDiGraph,
    route: Route,
    test_crimes: gpd.GeoDataFrame,
    radius_m: float = config.CRIME_NEAR_ROUTE_M,
    weights: Weights = Weights(),
    crime_index: STRtree | None = None,
) -> dict[str, float]:
    """Measure one route.

    Returns {"length_m", "crimes_passed", "pct_lit", "isolated_m"}:
      crimes_passed = test-period crimes within radius_m of the route. Each
                      crime counts ONCE, even if it is near several of the
                      route's streets.
      pct_lit       = share of route length with lights_per_100m >= threshold
      isolated_m    = metres on streets with isolated == 1
    Pass crime_index (an STRtree over test_crimes.geometry) when measuring
    many routes, so it is built only once.
    """
    stats = routing.route_stats(G, route, weights)
    crimes_passed = 0
    if len(route.nodes) > 1 and len(test_crimes):
        tree = crime_index if crime_index is not None else STRtree(test_crimes.geometry.values)
        near = tree.query(route_line(G, route, weights), predicate="dwithin", distance=radius_m)
        crimes_passed = int(len(np.unique(near)))
    return {
        "length_m": stats["length_m"],
        "crimes_passed": crimes_passed,
        "pct_lit": stats["pct_lit"],
        "isolated_m": stats["isolated_m"],
    }


def evaluate_trips(
    G: nx.MultiDiGraph,
    trips: list[Trip],
    test_crimes: gpd.GeoDataFrame,
    weights: Weights = Weights(),
) -> pd.DataFrame:
    """Build all three routes for every trip and measure them.

    Returns one row per (trip, route):
    trip_id, risk_source, length_m, extra_pct, crimes_passed, pct_lit, isolated_m.
    extra_pct is how much longer than that trip's shortest route.
    G must already have model_risk_score (routing.attach_model_risk).
    """
    index = STRtree(test_crimes.geometry.values)
    rows = []
    for trip in trips:
        routes = routing.three_routes(G, trip.source, trip.target, weights)
        measured = {name: route_measures(G, route, test_crimes, weights=weights, crime_index=index)
                    for name, route in routes.items()}
        shortest = measured["none"]["length_m"]
        for name, m in measured.items():
            extra = 100 * (m["length_m"] / shortest - 1) if shortest > 0 else 0.0
            rows.append({"trip_id": trip.trip_id, "risk_source": name, **m, "extra_pct": extra})
    columns = ["trip_id", "risk_source", "length_m", "extra_pct", "crimes_passed", "pct_lit", "isolated_m"]
    return pd.DataFrame(rows)[columns]


ROUTE_NAMES: dict[str, str] = {"none": "1 Shortest", "counts": "2 Safer (counts)", "model": "3 Safer (ML)"}


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Average of each measure per route type (the report's results table).

    Also crimes_per_km = all crimes passed / all km walked: a longer route has
    more chances to pass crimes, so per km is the fairer comparison.
    """
    grouped = results.groupby("risk_source")
    summary = pd.DataFrame({
        "trips": grouped.size(),
        "mean_length_m": grouped["length_m"].mean(),
        "mean_extra_pct": grouped["extra_pct"].mean(),
        "median_extra_pct": grouped["extra_pct"].median(),
        "total_crimes_passed": grouped["crimes_passed"].sum(),
        "mean_crimes_passed": grouped["crimes_passed"].mean(),
        "crimes_per_km": grouped["crimes_passed"].sum() / (grouped["length_m"].sum() / 1000),
        "mean_pct_lit": grouped["pct_lit"].mean(),
        "mean_isolated_m": grouped["isolated_m"].mean(),
    })
    order = [r for r in ROUTE_NAMES if r in summary.index]
    summary = summary.loc[order].reset_index()
    summary.insert(1, "route", summary["risk_source"].map(ROUTE_NAMES))
    return summary


def gate_check2(
    results: pd.DataFrame,
    resamples: int = config.BOOTSTRAP_RESAMPLES,
    confidence: float = config.CHECK2_CONFIDENCE,
    max_extra_gap_pct: float = config.CHECK2_MAX_EXTRA_GAP_PCT,
    seed: int = config.RANDOM_SEED,
) -> dict[str, object]:
    """Phase 4, check 2: does Route 3 pass fewer real crimes than Route 2 for
    about the same extra distance? (Rule fixed in config before Phase 6.)

    fewer: Route 3's total crimes passed minus Route 2's is below 0, and so is
           the upper end of its paired bootstrap range (trips resampled with
           replacement; each trip keeps its Route 2 and Route 3 together).
    same extra: the mean extra % of the two routes differ by at most
           max_extra_gap_pct percentage points.
    """
    wide = results.pivot(index="trip_id", columns="risk_source", values=["crimes_passed", "extra_pct"])
    diff = (wide[("crimes_passed", "model")] - wide[("crimes_passed", "counts")]).to_numpy()
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(diff), size=(resamples, len(diff)))
    boot = diff[picks].sum(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(boot, [tail, 1 - tail])
    extra_counts = float(wide[("extra_pct", "counts")].mean())
    extra_model = float(wide[("extra_pct", "model")].mean())
    fewer = bool(diff.sum() < 0 and high < 0)
    same_extra = bool(abs(extra_model - extra_counts) <= max_extra_gap_pct)
    return {
        "trips": len(diff),
        "crimes_route2": int(wide[("crimes_passed", "counts")].sum()),
        "crimes_route3": int(wide[("crimes_passed", "model")].sum()),
        "difference_3_minus_2": int(diff.sum()),
        "difference_low": float(low), "difference_high": float(high),
        "trips_route3_fewer": int((diff < 0).sum()), "trips_route3_more": int((diff > 0).sum()),
        "trips_tied": int((diff == 0).sum()),
        "fewer_crimes": fewer,
        "mean_extra_pct_route2": extra_counts, "mean_extra_pct_route3": extra_model,
        "same_extra_distance": same_extra,
        "check2_passes": fewer and same_extra,
    }


def decision_gate(check1_passes: bool | None, check2: dict[str, object]) -> dict[str, object]:
    """Phase 4: the final decision. Route 3 (ML) becomes the demo's main safer
    route only if BOTH checks pass; otherwise Route 2 (counts). All three routes
    are always built and reported. check1_passes is None if Phase 3's
    --final-test has not been run (then the decision is not final)."""
    both = bool(check1_passes) and bool(check2["check2_passes"])
    return {
        "check1_passes": check1_passes,
        "check2_passes": check2["check2_passes"],
        "main_safer_route": "3 Safer (ML)" if both else "2 Safer (counts)",
        "final": check1_passes is not None,
    }


def check_astar_matches_dijkstra(
    G: nx.MultiDiGraph,
    trips: list[Trip],
    weights: Weights = Weights(),
) -> pd.DataFrame:
    """For every trip and route type, compare A* cost with Dijkstra cost.

    Returns columns: trip_id, risk_source, astar_cost, dijkstra_cost, match (bool).
    """
    rows = []
    for trip in trips:
        for name in ROUTE_NAMES:
            w = Weights() if name == "none" else weights
            astar = routing.astar(G, trip.source, trip.target, w, name).cost
            dijkstra = routing.dijkstra_cost(G, trip.source, trip.target, w, name)
            rows.append({"trip_id": trip.trip_id, "risk_source": name, "astar_cost": astar,
                         "dijkstra_cost": dijkstra, "match": math.isclose(astar, dijkstra, rel_tol=1e-9)})
    return pd.DataFrame(rows)

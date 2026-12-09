"""Phase 5: costs, heuristic, A* search, the routes and the user paths.

The map is a graph: intersections are nodes, street segments are edges. Each
street gets a cost, and A* finds the route with the lowest total cost.

Cost of one street (edge_cost):
    Route 1 (risk_source="none"):   cost = length
    Route 2 (risk_source="counts"): cost = length * (1 + w_crime*crime_score
                                                     + w_dark*darkness
                                                     + w_isolated*isolated)
    Route 3 (risk_source="model"):  same as Route 2, but crime_score is replaced
                                    by model_risk_score (the ML risk).
Every penalty is >= 0, so a street always costs at least its length.

A* (astar, our own implementation): a priority queue ordered by cost so far +
an estimate of the cost left. The estimate is the straight-line distance to
the end times heuristic_factor(G), the smallest street length / straight-line
ratio in the graph. It never overestimates, so A* returns the cheapest route;
dijkstra_cost checks this.

What is in this file:
    inputs          attach_model_risk (puts the ML risk on the streets),
                    nearest_node (a map point -> start/end intersection)
    search          edge_cost, straight_line_heuristic, heuristic_factor,
                    astar, dijkstra_cost
    Routes 1-3      shortest_route, safer_route_counts, safer_route_model,
                    three_routes (the evaluation, weights config.DEFAULT_WEIGHTS)
    user paths      user_routes ("shortest", "fewest_incidents", "best_lit"),
                    preset_weights, preset_route, describe_user_routes
                    (weights config.PRESET_WEIGHTS, source config.USER_CRIME_SOURCE)
    live incidents  add_incident (the demo's "add incident": raises the crime
                    numbers around one corner so the paths re-route)
    describing      route_stats, compare_to_shortest (the app's sentences)
"""

from __future__ import annotations

import heapq
import itertools
import math
import warnings
import weakref
from dataclasses import dataclass, field
from typing import Literal

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, Point

from saferoutes import config, street_graph

RiskSource = Literal["none", "counts", "model"]

# Which edge attribute holds the crime number for each route type.
CRIME_ATTRIBUTE: dict[RiskSource, str | None] = {
    "none": None,
    "counts": "crime_score",
    "model": "model_risk_score",
}


@dataclass(frozen=True)
class Weights:
    """How much each penalty matters. 0 = ignore it."""

    crime: float = config.DEFAULT_WEIGHTS["crime"]
    dark: float = config.DEFAULT_WEIGHTS["dark"]
    isolated: float = config.DEFAULT_WEIGHTS["isolated"]

    def __post_init__(self) -> None:
        """Refuse negative weights."""
        # A negative weight could make a street cheaper than its length, which
        # breaks the straight-line heuristic (A* could miss the best route).
        if min(self.crime, self.dark, self.isolated) < 0:
            raise ValueError(f"Weights must be >= 0, got {self}")


@dataclass
class Route:
    """One route found by A*."""

    nodes: list[int]               # intersections from start to end
    risk_source: RiskSource
    length_m: float                # total walking distance
    cost: float                    # total cost A* minimized
    nodes_expanded: int = 0        # how many intersections A* explored
    stats: dict[str, float] = field(default_factory=dict)  # filled in by evaluation


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def attach_model_risk(G: nx.MultiDiGraph, node_risk: pd.DataFrame) -> None:
    """Add model_risk_score to every edge. Edits G in place.

    Uses the PROBABILITY column of node_risk (columns node_id, probability,
    risk_score) and street_graph.street_scores, the same function that makes
    crime_score: average of the two end intersections, divided by the average
    over all streets, same cap. So crime_score and model_risk_score are on the
    same scale and the same w_crime means the same thing for Routes 2 and 3.

    Every intersection in G must have a probability; a missing one raises
    ValueError (predict for all intersections, not only the training ones).

    Load node_risk with street_graph.read_node_table(path, G), which checks
    the file was made from this map. If it carries a map ID (in .attrs) that
    differs from G's, this raises ValueError too.
    """
    file_map = node_risk.attrs.get("map_id")
    if file_map is not None and file_map != street_graph.map_id(G):
        raise ValueError(
            f"node_risk was made from a different street map (map ID {file_map}, "
            f"this map is {street_graph.map_id(G)}); its node IDs point at the wrong intersections."
        )
    probability = node_risk.set_index("node_id")["probability"]
    missing = set(G.nodes) - set(probability.index)
    if missing:
        raise ValueError(
            f"{len(missing):,} intersections have no ML probability (e.g. {sorted(missing)[:3]}). "
            "predict_node_risk must cover every intersection in the graph."
        )
    _, score, average = street_graph.street_scores(G, probability)
    for i, (_, _, data) in enumerate(G.edges(data=True)):
        data["model_risk_score"] = round(float(score[i]), 3)
    G.graph["model_risk_average"] = round(average, 6)


def nearest_node(
    G: nx.MultiDiGraph,
    x: float,
    y: float,
    max_distance_m: float = config.ROUTE_SNAP_MAX_M,
) -> tuple[int, float]:
    """Turn a point (x, y in config.CRS_METRES) into a start or end intersection.

    1. If an intersection is within config.INTERSECTION_SNAP_M (15 m), use it.
       (Standing at a corner: that corner.)
    2. Otherwise find the nearest STREET and use whichever of its two ends is
       closer along the street. (Standing mid-block: the nearer end of that block.)
    3. If even the nearest street is farther than max_distance_m, the point is
       outside the map: raise ValueError.

    Returns (intersection id, snap distance in metres from the point to that
    intersection). The search indexes are built once per graph and reused.
    """
    point = Point(x, y)
    node_ids, node_tree = _node_index(G)
    distance, i = node_tree.query([x, y])
    if distance <= config.INTERSECTION_SNAP_M:
        return node_ids[i], float(distance)

    edges, lines, edge_tree = _edge_index(G)
    j = int(edge_tree.query_nearest(point, return_distance=False)[0])
    line = lines[j]
    if line.distance(point) > max_distance_m:
        raise ValueError(
            f"Point ({x:.0f}, {y:.0f}) is {line.distance(point):.0f} m from the nearest street "
            f"(limit {max_distance_m:g} m): it is probably outside the study area."
        )
    u, v = edges[j]
    end = u if line.project(point) <= line.length / 2 else v
    return end, float(point.distance(Point(G.nodes[end]["x"], G.nodes[end]["y"])))


# ---------------------------------------------------------------------------
# Cost and heuristic
# ---------------------------------------------------------------------------
def edge_cost(edge: dict[str, float], weights: Weights, risk_source: RiskSource) -> float:
    """Cost of walking one street.

    `edge` is the edge's attribute dictionary (length, darkness, isolated,
    crime_score, model_risk_score, ...). Always >= edge["length"].

        Route 1 ("none"):   length
        Route 2 ("counts"): length * (1 + w_crime*crime_score      + w_dark*darkness + w_isolated*isolated)
        Route 3 ("model"):  length * (1 + w_crime*model_risk_score + w_dark*darkness + w_isolated*isolated)

    Example: 100 m, crime_score 6, darkness 0.5, isolated 1, weights 0.03/0.5/0.5
             -> 100 * (1 + 0.18 + 0.25 + 0.5) = 193.
    """
    attribute = CRIME_ATTRIBUTE[risk_source]
    if attribute is None:                                  # Route 1: shortest
        return edge["length"]
    penalty = (
        weights.crime * edge[attribute]
        + weights.dark * edge["darkness"]
        + weights.isolated * edge["isolated"]
    )
    return edge["length"] * (1.0 + penalty)


def straight_line_heuristic(G: nx.MultiDiGraph, node: int, goal: int) -> float:
    """Straight-line distance in metres from node to goal, times
    heuristic_factor(G) (at most 1).

    Never overestimates, because no street costs less than heuristic_factor
    times the straight line between its ends (edge_cost is always >= length),
    so A* still finds the cheapest route. It is also consistent, so A* never
    has to re-open a finished intersection.
    """
    a, b = G.nodes[node], G.nodes[goal]
    return heuristic_factor(G) * math.hypot(b["x"] - a["x"], b["y"] - a["y"])


def heuristic_factor(G: nx.MultiDiGraph) -> float:
    """The smallest (street length / straight line between its two ends) over
    every street of G, capped at 1. Computed once per graph and remembered.

    Why: merging close intersections (Phase 2) moves each merged corner to the
    middle of its group, but streets keep their original length. So a few
    streets end up slightly SHORTER than the straight line between their moved
    ends (on the study-area map: 18.6% of streets, by at most about 4 m;
    smallest ratio about 0.997). Plain straight-line distance could then
    overestimate by a hair and A* could miss the cheapest route by a few cm.
    Scaling by this factor makes the guess safe again, and costs almost no speed.
    Street lengths are assumed not to change after the first call on a graph.
    """
    cache, key = _cache(G), "heuristic_factor"
    if key not in cache:
        factor = 1.0
        for u, v, data in G.edges(data=True):
            if u == v:
                continue
            a, b = G.nodes[u], G.nodes[v]
            straight = math.hypot(b["x"] - a["x"], b["y"] - a["y"])
            if straight > 0:
                factor = min(factor, data["length"] / straight)
        cache[key] = (factor,)
    return cache[key][0]


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def astar(
    G: nx.MultiDiGraph,
    source: int,
    target: int,
    weights: Weights,
    risk_source: RiskSource,
) -> Route:
    """Our own A* implementation (priority queue on cost so far + heuristic).

    Where two intersections are joined by several edges, use the cheapest.
    Loop streets (start = end) are skipped: they can never shorten a route.
    Raises nx.NetworkXNoPath if target can't be reached.
    """
    if source not in G or target not in G:
        raise nx.NodeNotFound(f"source {source} or target {target} is not in the graph")
    if source == target:
        return Route(nodes=[source], risk_source=risk_source, length_m=0.0, cost=0.0)

    best_cost = {source: 0.0}             # cheapest known cost from source to each intersection
    came_from: dict = {}                  # intersection -> (previous intersection, street length)
    finished: set = set()
    tie = itertools.count()               # breaks ties so node ids are never compared
    factor = heuristic_factor(G)          # looked up once per search, not once per step
    gx, gy = G.nodes[target]["x"], G.nodes[target]["y"]

    def guess(n) -> float:                # = straight_line_heuristic(G, n, target)
        """Admissible estimate of the cost left from n to the target: straight-line distance x
        heuristic_factor."""
        return factor * math.hypot(gx - G.nodes[n]["x"], gy - G.nodes[n]["y"])

    queue = [(guess(source), next(tie), source)]

    while queue:
        _, _, node = heapq.heappop(queue)
        if node in finished:
            continue                      # an older, more expensive copy of this intersection
        if node == target:
            return _build_route(came_from, source, target, best_cost[target], risk_source, len(finished))
        finished.add(node)

        for neighbour, streets in G[node].items():
            if neighbour == node or neighbour in finished:
                continue
            edge = min(streets.values(), key=lambda e: edge_cost(e, weights, risk_source))
            new_cost = best_cost[node] + edge_cost(edge, weights, risk_source)
            if new_cost < best_cost.get(neighbour, math.inf):
                best_cost[neighbour] = new_cost
                came_from[neighbour] = (node, edge["length"])
                estimate = new_cost + guess(neighbour)
                heapq.heappush(queue, (estimate, next(tie), neighbour))

    raise nx.NetworkXNoPath(f"No route from {source} to {target}.")


def dijkstra_cost(
    G: nx.MultiDiGraph,
    source: int,
    target: int,
    weights: Weights,
    risk_source: RiskSource,
) -> float:
    """Total cost of the cheapest route according to networkx's Dijkstra.
    Used only to check that astar() is correct. Uses the SAME edge_cost, and
    the cheapest of several parallel streets, exactly like astar()."""

    def cost(u, v, streets) -> float:     # streets = {key: attribute dict} for every u -> v street
        """Cost of going from u to v: the cheapest of the parallel streets, as in astar()."""
        return min(edge_cost(edge, weights, risk_source) for edge in streets.values())

    return nx.dijkstra_path_length(G, source, target, weight=cost)


def shortest_route(G: nx.MultiDiGraph, source: int, target: int) -> Route:
    """Route 1: plain shortest path (cost = length)."""
    return astar(G, source, target, Weights(), "none")


def safer_route_counts(
    G: nx.MultiDiGraph, source: int, target: int, weights: Weights = Weights()
) -> Route:
    """Route 2: safety numbers with the fallback crime count (no ML)."""
    return astar(G, source, target, weights, "counts")


def safer_route_model(
    G: nx.MultiDiGraph, source: int, target: int, weights: Weights = Weights()
) -> Route:
    """Route 3: same formula as Route 2, crime number from the ML model.

    The graph must already have model_risk_score on its streets: run
    attach_model_risk first.
    """
    first_edge = next(iter(G.edges(data=True)), (None, None, {}))[2]
    if "model_risk_score" not in first_edge:
        raise ValueError("No model_risk_score on the streets: run routing.attach_model_risk(G, node_risk) first.")
    return astar(G, source, target, weights, "model")


def three_routes(
    G: nx.MultiDiGraph, source: int, target: int, weights: Weights = Weights()
) -> dict[RiskSource, Route]:
    """All three routes for one trip, keyed "none", "counts", "model".
    Routes 2 and 3 always get the same weights."""
    return {
        "none": shortest_route(G, source, target),
        "counts": safer_route_counts(G, source, target, weights),
        "model": safer_route_model(G, source, target, weights),
    }


def preset_weights(preset: str, source: RiskSource) -> Weights:
    """The frozen weights of a user preset ("fewest_incidents" or "best_lit")
    for one crime source ("counts" or "model"), from config.PRESET_WEIGHTS."""
    try:
        return Weights(**config.PRESET_WEIGHTS[(preset, source)])
    except KeyError:
        raise ValueError(f"No preset weights for ({preset!r}, {source!r}); "
                         f"known: {sorted(config.PRESET_WEIGHTS)}") from None


def preset_route(
    G: nx.MultiDiGraph, source: int, target: int, preset: str, crime_source: RiskSource
) -> Route:
    """One user preset's route: A* with that preset's frozen weights and the
    given crime source ("counts" uses crime_score, "model" model_risk_score)."""
    if crime_source == "model" and not has_model_scores(G):
        raise ValueError("No model_risk_score on the streets: run routing.attach_model_risk(G, node_risk) first.")
    return astar(G, source, target, preset_weights(preset, crime_source), crime_source)


def has_model_scores(G: nx.MultiDiGraph) -> bool:
    """True if attach_model_risk has put model_risk_score on the streets."""
    first_edge = next(iter(G.edges(data=True)), (None, None, {}))[2]
    return "model_risk_score" in first_edge


def user_routes(
    G: nx.MultiDiGraph,
    source: int,
    target: int,
    crime_source: RiskSource = config.USER_CRIME_SOURCE,
) -> dict[str, Route]:
    """The three paths users get: "shortest", "fewest_incidents", "best_lit"
    (labels in config.USER_PATH_LABELS), with the frozen preset weights.

    crime_source is config.USER_CRIME_SOURCE by default ("model"). If it is
    "model" but the graph has no model_risk_score (ML files missing or not
    attached), it falls back to "counts" with a warning instead of failing.
    Each Route's risk_source says which crime source it really used.
    """
    if crime_source == "model" and not has_model_scores(G):
        warnings.warn("No ML scores on this graph (run attach_model_risk with node_risk_*.parquet): "
                      "using past counts for the user paths.", stacklevel=2)
        crime_source = "counts"
    return {
        "shortest": shortest_route(G, source, target),
        "fewest_incidents": preset_route(G, source, target, "fewest_incidents", crime_source),
        "best_lit": preset_route(G, source, target, "best_lit", crime_source),
    }


def describe_user_routes(G: nx.MultiDiGraph, routes: dict[str, Route]) -> dict[str, dict[str, object]]:
    """Stats and one sentence per user path, for the app.

    Returns {path: {"label", "stats" (route_stats), "sentence"}}. The shortest
    path's sentence gives its length; the others compare with the shortest
    (compare_to_shortest).
    """
    stats = {}
    for name, route in routes.items():
        weights = Weights() if name == "shortest" else preset_weights(name, route.risk_source)
        stats[name] = route_stats(G, route, weights)
    out = {}
    for name in routes:
        if name == "shortest":
            sentence = f"Shortest: {stats[name]['length_m']:.0f} m, {stats[name]['pct_lit']:.0f}% of the path lit."
        else:
            sentence = compare_to_shortest(stats[name], stats["shortest"])
        out[name] = {"label": config.USER_PATH_LABELS[name], "stats": stats[name], "sentence": sentence}
    return out


def add_incident(G: nx.MultiDiGraph, node: int, count: int = 1) -> int:
    """Record `count` new incidents at one corner (the demo's "add incident"
    button), so every path re-routes around it right away. Edits G in place.

    Every street touching the corner gets the same rise in BOTH crime numbers:
        past_crimes  += count / 2          (a street's number is the average of its two ends)
        crime_score  += (count / 2) / city average   (G.graph["crime_score_average"]), capped
        model_risk_score rises by the same amount, capped, so the ML paths react too
        (the model itself is not re-run; this is the same "one more incident here"
        on the same scale).
    Returns the number of streets changed.
    """
    average = float(G.graph.get("crime_score_average") or 1.0)
    rise = (count / 2) / average
    changed = 0
    streets = list(G.out_edges(node, keys=True)) + list(G.in_edges(node, keys=True))
    for u, v, k in set(streets):
        data = G.edges[u, v, k]
        data["past_crimes"] = data.get("past_crimes", 0.0) + count / 2
        data["crime_score"] = min(data.get("crime_score", 0.0) + rise, config.CRIME_SCORE_CAP)
        if "model_risk_score" in data:
            data["model_risk_score"] = min(data["model_risk_score"] + rise, config.CRIME_SCORE_CAP)
        changed += 1
    return changed


# ---------------------------------------------------------------------------
# Describing a route (the app and the evaluation use the same numbers)
# ---------------------------------------------------------------------------
def route_stats(G: nx.MultiDiGraph, route: Route, weights: Weights = Weights()) -> dict[str, float]:
    """Length, % of length lit, isolated metres and past-crime exposure of one route.

    Walks the route street by street, using the same street A* used (the
    cheapest of any parallel streets, for that route's cost). Saves the result
    in route.stats and returns it.
        length_m     total walking distance
        pct_lit      % of the path length on streets with at least
                     config.DARK_THRESHOLD_LIGHTS_PER_100M lights per 100 m
        isolated_m   metres on isolated streets (paths, lanes, underpasses ...)
        past_crimes  sum of past_crimes on the streets used (what the route was
                     told to avoid; Phase 6 measures REAL later crimes separately)
    """
    total = lit = isolated = crimes = 0.0
    for u, v in zip(route.nodes[:-1], route.nodes[1:]):
        edge = min(G[u][v].values(), key=lambda e: edge_cost(e, weights, route.risk_source))
        length = edge["length"]
        total += length
        if edge.get("lights_per_100m", 0.0) >= config.DARK_THRESHOLD_LIGHTS_PER_100M:
            lit += length
        if edge.get("isolated", 0):
            isolated += length
        crimes += edge.get("past_crimes", 0.0)
    route.stats = {
        "length_m": total,
        "pct_lit": 100.0 * lit / total if total else 0.0,
        "isolated_m": isolated,
        "past_crimes": crimes,
    }
    return route.stats


def compare_to_shortest(safer: dict[str, float], shortest: dict[str, float]) -> str:
    """One readable sentence comparing a safer route's stats with the shortest's.

    Lit is the difference in the share of the path length on well-lit
    streets, with both shares shown so it can't be misread
    (55% -> 80% lit = "25% more of the path length is lit (55% -> 80%)").
    Distance is % longer. Wording avoids calling places "dangerous".
    Example: "25% more of the path length is lit (55% -> 80%), 400 m less isolated,
              4 fewer past incidents at corners on the way, for 12% more walking (+250 m)."
    """
    if not shortest["length_m"]:
        return "Start and end are the same place."
    extra_m = safer["length_m"] - shortest["length_m"]
    extra_pct = 100.0 * extra_m / shortest["length_m"]
    lit_change = safer["pct_lit"] - shortest["pct_lit"]
    more_or_less = "more" if lit_change >= 0 else "less"
    isolated_change = shortest["isolated_m"] - safer["isolated_m"]
    incident_change = shortest["past_crimes"] - safer["past_crimes"]
    return (
        f"{abs(lit_change):.0f}% {more_or_less} of the path length is lit "
        f"({shortest['pct_lit']:.0f}% -> {safer['pct_lit']:.0f}%), "
        f"{abs(isolated_change):.0f} m {'less' if isolated_change >= 0 else 'more'} isolated, "
        f"{abs(incident_change):.0f} {'fewer' if incident_change >= 0 else 'more'} past incidents at corners on the way, "
        f"for {extra_pct:.0f}% {'more' if extra_m >= 0 else 'less'} walking ({extra_m:+.0f} m)."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
# Per-graph caches (search indexes, heuristic factor), built once per graph.
# Keyed by the graph object itself through weak references, so a cache entry
# disappears with its graph and can never be picked up by a later graph that
# happens to reuse the same memory address (id).
_INDEXES: "weakref.WeakKeyDictionary[nx.MultiDiGraph, dict[str, tuple]]" = weakref.WeakKeyDictionary()


def _cache(G: nx.MultiDiGraph) -> dict[str, tuple]:
    """The cache dictionary of graph G."""
    if G not in _INDEXES:
        _INDEXES[G] = {}
    return _INDEXES[G]


def _node_index(G: nx.MultiDiGraph) -> tuple[list, cKDTree]:
    """k-d tree over intersection positions, for the nearest-intersection search."""
    cache, key = _cache(G), "nodes"
    if key not in cache or len(cache[key][0]) != G.number_of_nodes():
        ids = list(G.nodes)
        xy = np.array([(G.nodes[n]["x"], G.nodes[n]["y"]) for n in ids])
        cache[key] = (ids, cKDTree(xy))
    return cache[key]


def _edge_index(G: nx.MultiDiGraph) -> tuple[list, list, STRtree]:
    """R-tree over street shapes, for the nearest-street search. Uses each
    street's geometry, or a straight line between its ends if it has none.
    Each street is stored once (u -> v and v -> u are the same street)."""
    cache, key = _cache(G), "edges"
    if key not in cache or cache[key][3] != G.number_of_edges():
        edges, lines, seen = [], [], set()
        for u, v, data in G.edges(data=True):
            if u == v or (v, u) in seen:
                continue
            seen.add((u, v))
            line = data.get("geometry")
            if line is None:
                line = LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
            edges.append((u, v))
            lines.append(line)
        cache[key] = (edges, lines, STRtree(lines), G.number_of_edges())
    edges, lines, tree, _ = cache[key]
    return edges, lines, tree


def _build_route(
    came_from: dict, source, target, cost: float, risk_source: RiskSource, nodes_expanded: int
) -> Route:
    """Follow came_from back from target to source and package the Route."""
    nodes, length, node = [target], 0.0, target
    while node != source:
        node, street_length = came_from[node]
        nodes.append(node)
        length += street_length
    nodes.reverse()
    return Route(nodes=nodes, risk_source=risk_source, length_m=length, cost=cost,
                 nodes_expanded=nodes_expanded)

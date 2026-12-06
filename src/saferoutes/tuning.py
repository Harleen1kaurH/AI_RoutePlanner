"""Phase 5: pick ONE shared set of weights for Routes 2 and 3.

Owner: Routing person

Routes 2 and 3 must use the same weights, so the only difference between
them is the crime number (crime_score vs model_risk_score). The weights are
picked here, before Phase 6, by trying every combination in
config.TUNING_GRID on PRACTICE trips:

1. Practice trips: config.TUNING_N_TRIPS trips with config.TUNING_SEED, the
   same rules as Phase 6 (evaluation.sample_trips), with every Phase 6 trip
   removed. So tuning and grading never share a trip.
2. Only what the routes already know is measured: length, lighting,
   isolation and past crimes (all from before config.TEST_CUTOFF). Real
   Oct-Dec 2025 crimes are never opened here; Phase 6 uses them.
3. For each combination and each safer route (2 and 3), compared with the
   shortest route on the same trip:
       within_detour    share of trips at most config.MAX_DETOUR_RATIO x shortest
       median_extra_pct median % longer than the shortest
       dark_cut         share of the shortest routes' unlit metres avoided
       isolated_cut     share of the shortest routes' isolated metres avoided
       past_crime_cut   share of the shortest routes' past crimes avoided
       safety_gain      average of the three cuts
   Each cut is 1 - (total over trips for the route) / (total for the shortest),
   so a trip with nothing to avoid doesn't divide by zero.
4. Rule (pick_weights): a combination passes only if BOTH routes keep at
   least config.TUNING_MIN_SHARE_WITHIN_DETOUR of trips within the detour
   limit. Among those, the highest safety_gain averaged over both routes wins
   (all three cuts, so the rule doesn't favour Route 2, which directly
   minimises past crimes). A tie goes to the smaller weights.

Inputs:  config.STREET_GRAPH_EVAL, config.NODE_RISK_EVAL
Output:  config.WEIGHT_TUNING (one row per combination); the chosen weights
         go into config.DEFAULT_WEIGHTS by hand, before Phase 6.
"""

from __future__ import annotations

import itertools
import time

import networkx as nx
import numpy as np
import pandas as pd

from saferoutes import config, evaluation, routing, street_graph
from saferoutes.evaluation import Trip
from saferoutes.routing import Weights

SAFER_ROUTES: tuple[routing.RiskSource, ...] = ("counts", "model")


def weight_grid(grid: dict[str, tuple[float, ...]] = config.TUNING_GRID) -> list[Weights]:
    """Every combination of the candidate values (crime x dark x isolated)."""
    return [Weights(crime=c, dark=d, isolated=i)
            for c, d, i in itertools.product(grid["crime"], grid["dark"], grid["isolated"])]


def practice_trips(
    G: nx.MultiDiGraph,
    n: int = config.TUNING_N_TRIPS,
    seed: int = config.TUNING_SEED,
) -> list[Trip]:
    """Practice trips: Phase 6's trip rules with another seed, minus every
    Phase 6 trip (evaluation.sample_trips with config.RANDOM_SEED)."""
    test_trips = evaluation.sample_trips(G, config.EVAL_N_TRIPS, seed=config.RANDOM_SEED)
    exclude = {(t.source, t.target) for t in test_trips}
    return evaluation.sample_trips(G, n, seed=seed, exclude=exclude)


def _known_measures(G: nx.MultiDiGraph, route: routing.Route, weights: Weights) -> dict[str, float]:
    """Length, unlit metres, isolated metres and past crimes of one route
    (route_stats, with lit turned into unlit metres)."""
    stats = routing.route_stats(G, route, weights)
    return {
        "length_m": stats["length_m"],
        "dark_m": stats["length_m"] * (1 - stats["pct_lit"] / 100),
        "isolated_m": stats["isolated_m"],
        "past_crimes": stats["past_crimes"],
    }


def _cut(route_total: float, shortest_total: float) -> float:
    """Share of the shortest routes' total avoided (0 if there was nothing to avoid)."""
    return 1 - route_total / shortest_total if shortest_total > 0 else 0.0


def tuning_table(
    G: nx.MultiDiGraph,
    trips: list[Trip],
    grid: list[Weights],
    progress: bool = True,
) -> pd.DataFrame:
    """Try every weight combination on every trip, for Routes 2 and 3.

    G must already have model_risk_score (routing.attach_model_risk).
    Returns one row per (combination, route) with the measures described in
    the module docstring.
    """
    shortest = [_known_measures(G, routing.shortest_route(G, t.source, t.target), Weights())
                for t in trips]
    short_len = np.array([s["length_m"] for s in shortest])
    short_totals = {k: sum(s[k] for s in shortest) for k in ("dark_m", "isolated_m", "past_crimes")}

    rows = []
    start = time.time()
    for k, weights in enumerate(grid, 1):
        for risk_source in SAFER_ROUTES:
            measures = [_known_measures(G, routing.astar(G, t.source, t.target, weights, risk_source), weights)
                        for t in trips]
            length = np.array([m["length_m"] for m in measures])
            ratio = np.divide(length, short_len, out=np.ones_like(length), where=short_len > 0)
            cuts = {f"{name}_cut": _cut(sum(m[key] for m in measures), short_totals[key])
                    for name, key in (("dark", "dark_m"), ("isolated", "isolated_m"), ("past_crime", "past_crimes"))}
            rows.append({
                "w_crime": weights.crime, "w_dark": weights.dark, "w_isolated": weights.isolated,
                "route": risk_source,
                "within_detour": float(np.mean(ratio <= config.MAX_DETOUR_RATIO)),
                "median_extra_pct": float(100 * (np.median(ratio) - 1)),
                **cuts,
                "safety_gain": float(np.mean(list(cuts.values()))),
            })
        if progress:
            print(f"  {k}/{len(grid)} combinations ({time.time() - start:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def pick_weights(
    table: pd.DataFrame,
    min_share: float = config.TUNING_MIN_SHARE_WITHIN_DETOUR,
) -> tuple[Weights, pd.DataFrame]:
    """Apply the rule to a tuning_table result.

    Returns (the chosen Weights, one row per combination with both routes side
    by side, a 'passes' column and 'chosen' marking the winner, best first).
    Raises ValueError if no combination keeps both routes within the limit.
    """
    keys = ["w_crime", "w_dark", "w_isolated"]
    wide = table.pivot_table(index=keys, columns="route",
                             values=["within_detour", "median_extra_pct", "safety_gain"])
    wide.columns = [f"{measure}_{route}" for measure, route in wide.columns]
    wide = wide.reset_index()
    wide["passes"] = (wide["within_detour_counts"] >= min_share) & (wide["within_detour_model"] >= min_share)
    wide["safety_gain_both"] = (wide["safety_gain_counts"] + wide["safety_gain_model"]) / 2
    wide["weight_sum"] = wide[keys].sum(axis=1)

    ranked = wide.sort_values(["passes", "safety_gain_both", "weight_sum"],
                              ascending=[False, False, True]).reset_index(drop=True)
    if not ranked.loc[0, "passes"]:
        raise ValueError("No weight combination keeps both routes within the detour limit "
                         f"on {min_share:.0%} of trips: widen the grid towards smaller weights.")
    ranked["chosen"] = False
    ranked.loc[0, "chosen"] = True
    best = ranked.loc[0]
    chosen = Weights(crime=float(best["w_crime"]), dark=float(best["w_dark"]),
                     isolated=float(best["w_isolated"]))
    return chosen, ranked.drop(columns="weight_sum")


def run() -> tuple[Weights, pd.DataFrame]:
    """Load the eval graph and ML risk, tune, save config.WEIGHT_TUNING.
    Returns (chosen weights, the ranked table)."""
    start = time.time()
    G = street_graph.load_graph(config.STREET_GRAPH_EVAL)
    routing.attach_model_risk(G, street_graph.read_node_table(config.NODE_RISK_EVAL, G))
    trips = practice_trips(G)
    grid = weight_grid()
    print(f"Map: {G.number_of_nodes():,} intersections; {len(trips)} practice trips "
          f"(seed {config.TUNING_SEED}, no overlap with Phase 6); {len(grid)} combinations "
          f"({time.time() - start:.0f}s)", flush=True)

    table = tuning_table(G, trips, grid)
    chosen, ranked = pick_weights(table)

    config.WEIGHT_TUNING.parent.mkdir(parents=True, exist_ok=True)
    detail = table.merge(ranked[["w_crime", "w_dark", "w_isolated", "passes", "chosen"]],
                         on=["w_crime", "w_dark", "w_isolated"])
    detail.to_csv(config.WEIGHT_TUNING, index=False)
    return chosen, ranked


# ---------------------------------------------------------------------------
# Presets for the three user paths (fewest past incidents, best lit)
# ---------------------------------------------------------------------------
def pick_preset(
    table: pd.DataFrame,
    preset: str,
    source: routing.RiskSource,
    min_share: float = config.TUNING_MIN_SHARE_WITHIN_DETOUR,
) -> tuple[Weights, pd.DataFrame]:
    """Pick one preset's weights for one crime source from a tuning_table result
    made with config.PRESET_GRIDS[preset].

    Rule (config.PRESET_GOALS): among combinations where this route keeps at
    least min_share of trips within config.MAX_DETOUR_RATIO, the one with the
    biggest average of the preset's goal cuts wins; ties go to smaller weights.
    Returns (chosen Weights, this source's rows ranked best first, with
    'goal_score', 'passes' and 'chosen'). Raises ValueError if none passes.
    """
    keys = ["w_crime", "w_dark", "w_isolated"]
    rows = table[table["route"] == source].copy()
    rows["goal_score"] = rows[list(config.PRESET_GOALS[preset])].mean(axis=1)
    rows["passes"] = rows["within_detour"] >= min_share
    rows["weight_sum"] = rows[keys].sum(axis=1)
    ranked = rows.sort_values(["passes", "goal_score", "weight_sum"],
                              ascending=[False, False, True]).reset_index(drop=True)
    if ranked.empty or not ranked.loc[0, "passes"]:
        raise ValueError(f"No {preset} combination keeps the {source} route within the detour "
                         f"limit on {min_share:.0%} of trips: try smaller weights.")
    ranked["chosen"] = False
    ranked.loc[0, "chosen"] = True
    best = ranked.loc[0]
    chosen = Weights(crime=float(best["w_crime"]), dark=float(best["w_dark"]),
                     isolated=float(best["w_isolated"]))
    return chosen, ranked.drop(columns="weight_sum").assign(preset=preset)


def run_presets() -> tuple[dict[tuple[str, str], Weights], pd.DataFrame]:
    """Tune every preset in config.PRESET_GRIDS, for both crime sources, on the
    practice trips. Saves config.PRESET_TUNING.

    Returns ({(preset, source): chosen Weights}, every row tried, ranked)."""
    start = time.time()
    G = street_graph.load_graph(config.STREET_GRAPH_EVAL)
    routing.attach_model_risk(G, street_graph.read_node_table(config.NODE_RISK_EVAL, G))
    trips = practice_trips(G)
    print(f"Map: {G.number_of_nodes():,} intersections; {len(trips)} practice trips "
          f"(seed {config.TUNING_SEED}, no overlap with Phase 6) ({time.time() - start:.0f}s)", flush=True)

    chosen: dict[tuple[str, str], Weights] = {}
    tables = []
    for preset, grid in config.PRESET_GRIDS.items():
        combos = weight_grid(grid)
        print(f"{preset}: {len(combos)} combinations x 2 crime sources", flush=True)
        table = tuning_table(G, trips, combos)
        for source in SAFER_ROUTES:
            chosen[(preset, source)], ranked = pick_preset(table, preset, source)
            tables.append(ranked)

    everything = pd.concat(tables, ignore_index=True)
    config.PRESET_TUNING.parent.mkdir(parents=True, exist_ok=True)
    everything.to_csv(config.PRESET_TUNING, index=False)
    return chosen, everything

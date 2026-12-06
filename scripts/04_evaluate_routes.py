"""Phase 6: compare the three routes on 100 random night trips, and Phase 4's
decision gate.

Run:  python scripts/04_evaluate_routes.py
Needs: outputs of 02_build_graph.py and 03_train_model.py (same map), with the
       weights in config.DEFAULT_WEIGHTS already fixed (scripts/tune_weights.py)
Makes: results/route_results.csv, results/route_summary.csv,
       results/astar_vs_dijkstra.csv, results/decision_gate_check2.csv,
       results/decision_gate.csv

The routes use only data from before config.TEST_CUTOFF (Oct 1, 2025); they
are graded on the real night crimes against the person of Oct-Dec 2025.
"""

import warnings

import geopandas as gpd
import pandas as pd

from saferoutes import config, evaluation, routing, street_graph
from saferoutes.routing import Weights


def main() -> None:
    """Run Phase 6 and the Phase 4 decision, save the results and print them."""
    # 1. Graph with crime numbers up to TEST_CUTOFF, plus the ML risk made at the same date
    G = street_graph.load_graph(config.STREET_GRAPH_EVAL)
    routing.attach_model_risk(G, street_graph.read_node_table(config.NODE_RISK_EVAL, G))
    weights = Weights()
    print(f"Map: {G.number_of_nodes():,} intersections. Weights: crime={weights.crime}, "
          f"dark={weights.dark}, isolated={weights.isolated}")

    # 2. Trips and the answer key
    trips = evaluation.sample_trips(G)
    test_crimes = evaluation.crimes_in_test_period(gpd.read_parquet(config.CRIME_CLEAN))
    print(f"{len(trips)} trips (seed {config.RANDOM_SEED}); {len(test_crimes):,} test-period crimes "
          f"(night, against the person, {config.TEST_CUTOFF} + {config.LABEL_MONTHS} months)")

    # 3. Build and measure all three routes on every trip
    results = evaluation.evaluate_trips(G, trips, test_crimes, weights)
    summary = evaluation.summarize(results)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.ROUTE_RESULTS, index=False)
    summary.to_csv(config.ROUTE_SUMMARY, index=False)

    # 4. A* must equal Dijkstra on every trip and route
    check = evaluation.check_astar_matches_dijkstra(G, trips, weights)
    check.to_csv(config.ASTAR_VS_DIJKSTRA, index=False)
    if not check["match"].all():
        warnings.warn(f"A* and Dijkstra disagree on {(~check['match']).sum()} routes: "
                      f"see {config.ASTAR_VS_DIJKSTRA}", stacklevel=2)

    # 5. Phase 4: check 2, then the final decision with check 1 from Phase 3
    check2 = evaluation.gate_check2(results)
    pd.DataFrame([check2]).to_csv(config.DECISION_GATE_CHECK2, index=False)
    check1 = None
    if config.DECISION_GATE_CHECK1.exists():
        check1 = bool(pd.read_csv(config.DECISION_GATE_CHECK1)["check1_passes"].iloc[0])
    decision = evaluation.decision_gate(check1, check2)
    pd.DataFrame([decision]).to_csv(config.DECISION_GATE, index=False)

    print("\nResults per route:")
    print(summary.drop(columns="risk_source").round(2).to_string(index=False))
    print(f"\nA* = Dijkstra on {check['match'].sum()} of {len(check)} routes")
    print(f"\nCheck 2: Route 3 passed {check2['crimes_route3']} crimes vs Route 2 {check2['crimes_route2']} "
          f"(difference {check2['difference_3_minus_2']}, "
          f"{config.CHECK2_CONFIDENCE:.0%} range {check2['difference_low']:.0f} to {check2['difference_high']:.0f}); "
          f"extra distance {check2['mean_extra_pct_route3']:.1f}% vs {check2['mean_extra_pct_route2']:.1f}%")
    print(f"  fewer crimes: {check2['fewer_crimes']}, same extra distance: {check2['same_extra_distance']} "
          f"-> check 2 {'PASSES' if check2['check2_passes'] else 'does not pass'}")
    print(f"Check 1 (Phase 3): {check1 if check1 is not None else 'not run yet (03_train_model.py --final-test)'}")
    print(f"\nDecision: main safer route in the demo = {decision['main_safer_route']}"
          f"{'' if decision['final'] else ' (not final: check 1 missing)'}")


if __name__ == "__main__":
    main()

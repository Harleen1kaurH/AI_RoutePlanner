"""Compare the user paths on the Phase 6 trips (real Oct-Dec 2025 crimes) and
apply the crime-source rule. Run AFTER scripts/tune_presets.py, with
config.PRESET_WEIGHTS frozen.

Run:  python scripts/compare_presets.py
Needs: street_graph_eval.graphml, node_risk_eval.parquet, crime_clean.parquet
Makes: results/preset_results.csv, preset_summary.csv, preset_decision.csv

Paths: shortest; fewest past incidents and best lit, each with the counts and
the ML crime source. The rule picks the crime source for "fewest past
incidents"; the source the app uses is set in config.USER_CRIME_SOURCE.
"""

import geopandas as gpd
import pandas as pd

from saferoutes import config, evaluation, routing, street_graph


def main() -> None:
    """Run the comparison, save the results and print them."""
    G = street_graph.load_graph(config.STREET_GRAPH_EVAL)
    routing.attach_model_risk(G, street_graph.read_node_table(config.NODE_RISK_EVAL, G))
    trips = evaluation.sample_trips(G)
    test_crimes = evaluation.crimes_in_test_period(gpd.read_parquet(config.CRIME_CLEAN))
    print(f"{len(trips)} trips (seed {config.RANDOM_SEED}); {len(test_crimes):,} test-period crimes")
    for (preset, source), w in config.PRESET_WEIGHTS.items():
        print(f"  {preset}/{source}: crime={w['crime']}, dark={w['dark']}, isolated={w['isolated']}")

    results = evaluation.evaluate_presets(G, trips, test_crimes)
    summary = evaluation.summarize_presets(results)
    decision = evaluation.decide_crime_source(results)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.PRESET_RESULTS, index=False)
    summary.to_csv(config.PRESET_SUMMARY, index=False)
    pd.DataFrame([decision]).to_csv(config.PRESET_DECISION, index=False)

    print("\nResults per path:")
    print(summary.round(2).to_string(index=False))
    print(f"\nFewest past incidents: ML passed {decision['crimes_model']} crimes, counts {decision['crimes_counts']} "
          f"(ML minus counts {decision['difference_model_minus_counts']}, "
          f"{config.SOURCE_DECISION_CONFIDENCE:.0%} range {decision['difference_low']:.0f} to "
          f"{decision['difference_high']:.0f}); mean extra ML {decision['mean_extra_pct_model']:.1f}%, "
          f"counts {decision['mean_extra_pct_counts']:.1f}%")
    print(f"Rule says: {decision['chosen_source']} ({decision['reason']})")
    print(f"Set config.USER_CRIME_SOURCE accordingly (now: {config.USER_CRIME_SOURCE!r}).")


if __name__ == "__main__":
    main()

"""Phase 5: pick the shared weights for Routes 2 and 3 (run BEFORE Phase 6).

Run:  python scripts/tune_weights.py
Needs: data/processed/street_graph_eval.graphml and node_risk_eval.parquet
       (from 02_build_graph.py and 03_train_model.py, same map)
Makes: results/weight_tuning.csv

Tries every combination in config.TUNING_GRID on practice trips (never the
Phase 6 trips, never the Oct-Dec 2025 crimes) and prints the winner. Copy the
winner into config.DEFAULT_WEIGHTS before running 04_evaluate_routes.py.
See saferoutes/tuning.py for the rule.
"""

from saferoutes import config, tuning


def main() -> None:
    """Run the tuning and print the best combinations."""
    chosen, ranked = tuning.run()
    columns = ["w_crime", "w_dark", "w_isolated", "passes",
               "within_detour_counts", "within_detour_model",
               "median_extra_pct_counts", "median_extra_pct_model", "safety_gain_both"]
    print("\nBest 10 combinations:")
    print(ranked[columns].head(10).round(3).to_string(index=False))
    print(f"\nChosen: crime={chosen.crime}, dark={chosen.dark}, isolated={chosen.isolated}")
    print(f"Put these in config.DEFAULT_WEIGHTS. All results: {config.WEIGHT_TUNING}")


if __name__ == "__main__":
    main()

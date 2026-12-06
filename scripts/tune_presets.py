"""Pick the weights of the user presets (fewest past incidents, best lit),
for both crime sources, on the practice trips. Run BEFORE comparing them on
the Phase 6 trips.

Run:  python scripts/tune_presets.py
Needs: data/processed/street_graph_eval.graphml and node_risk_eval.parquet
Makes: results/preset_tuning.csv

Copy the printed weights into config.PRESET_WEIGHTS. See saferoutes/tuning.py
(pick_preset) and config.PRESET_GRIDS / PRESET_GOALS for the rule.
"""

from saferoutes import config, tuning


def main() -> None:
    """Tune the presets and print the winners with their practice-trip numbers."""
    chosen, table = tuning.run_presets()
    columns = ["w_crime", "w_dark", "w_isolated", "within_detour", "median_extra_pct",
               "dark_cut", "isolated_cut", "past_crime_cut", "goal_score"]
    for (preset, source), weights in chosen.items():
        rows = table[(table["preset"] == preset) & (table["route"] == source)]
        print(f"\n{preset} with {source}: best 5")
        print(rows[columns].head(5).round(3).to_string(index=False))
        print(f"  -> chosen: crime={weights.crime}, dark={weights.dark}, isolated={weights.isolated}")
    print(f"\nAll results: {config.PRESET_TUNING}")


if __name__ == "__main__":
    main()

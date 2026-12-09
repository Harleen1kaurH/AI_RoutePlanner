"""Diagnostic: count real test-period crimes only at the corners each path
walks through (no 50 m band). Check 1: all corners of the route. Check 2: the
same without the start and end corners (every path shares them).

Run:  python scripts/diagnose_presets.py
Needs: street_graph_eval.graphml, node_risk_eval.parquet, crime_snapped.parquet
Makes: results/preset_corner_check.csv (one row per trip and path)
Changes nothing else: same trips, paths and frozen weights as compare_presets.py.
"""

import numpy as np
import pandas as pd

from saferoutes import config, evaluation, routing, street_graph


def main() -> None:
    """Count test-period crimes at the corners each user path walks through, for every Phase 6 trip, and
    save the table."""
    G = street_graph.load_graph(config.STREET_GRAPH_EVAL)
    routing.attach_model_risk(G, street_graph.read_node_table(config.NODE_RISK_EVAL, G))
    snapped = street_graph.read_node_table(config.CRIME_SNAPPED, G)
    start, end = pd.Timestamp(config.TEST_CUTOFF), pd.Timestamp(config.TEST_CUTOFF) + pd.DateOffset(months=config.LABEL_MONTHS)
    test = snapped[(snapped["occurred_date"] >= start) & (snapped["occurred_date"] < end)
                   & snapped["is_person"] & snapped["is_night"]]
    per_corner = test["node_id"].value_counts().to_dict()
    print(f"{len(test)} test-period crimes at {len(per_corner)} corners")

    rows = []
    for trip in evaluation.sample_trips(G):
        for path, preset, source in evaluation.PRESET_PATHS:
            route = (routing.astar(G, trip.source, trip.target, routing.preset_weights(preset, source), source)
                     if preset else routing.shortest_route(G, trip.source, trip.target))
            corners = route.nodes
            rows.append({"trip_id": trip.trip_id, "path": path,
                         "corners": len(corners),
                         "check1_crimes": sum(per_corner.get(n, 0) for n in corners),
                         "check2_crimes": sum(per_corner.get(n, 0) for n in corners[1:-1])})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS / "preset_corner_check.csv", index=False)

    order = [p for p, _, _ in evaluation.PRESET_PATHS]
    for check in ("check1_crimes", "check2_crimes"):
        wide = table.pivot(index="trip_id", columns="path", values=check)[order]
        print(f"\n{check}:")
        out = pd.DataFrame({"crimes": wide.sum(),
                            "fewer_than_shortest": (wide.lt(wide["shortest"], axis=0)).sum(),
                            "more": (wide.gt(wide["shortest"], axis=0)).sum(),
                            "same": (wide.eq(wide["shortest"], axis=0)).sum()})
        print(out.to_string())
        for a, b in [("fewest_incidents/counts", "shortest"), ("fewest_incidents/model", "shortest"),
                     ("fewest_incidents/model", "fewest_incidents/counts")]:
            d = (wide[a] - wide[b]).to_numpy()
            boot = d[np.random.default_rng(config.RANDOM_SEED).integers(0, len(d), (config.BOOTSTRAP_RESAMPLES, len(d)))].sum(1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            print(f"  {a} minus {b}: {d.sum():+d} (95% range {lo:+.0f} to {hi:+.0f})")
    corners = table.groupby("path")["corners"].mean()[order]
    print("\nmean corners per route:", corners.round(1).to_dict())


if __name__ == "__main__":
    main()

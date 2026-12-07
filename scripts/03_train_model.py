"""Phase 3: build the training table, train and score the models,
and save risk per intersection.

Run:  python scripts/03_train_model.py                # everything except the test score
      python scripts/03_train_model.py --final-test   # ONCE, when the model is final

Needs: output of 02_build_graph.py (and Phase 1)
Makes: data/processed/training_table.parquet, risk_model.joblib,
       node_risk_eval.parquet, node_risk_demo.parquet,
       results/experiment_log.csv, model_scores.csv, ablation.csv, calibration.csv
       and with --final-test: results/test_scores.csv, decision_gate_check1.csv

The test cut-off (Oct 1, 2025) is scored only with --final-test, and only
once: a second run refuses unless --rerun-test is given (and is logged).
"""

import argparse
import json

from saferoutes import risk_model


def main() -> None:
    """Read the options and run Phase 3."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--final-test", action="store_true",
                        help="also score the test cut-off and write decision-gate check 1 (do this ONCE)")
    parser.add_argument("--rerun-test", action="store_true",
                        help="allow --final-test although test scores already exist (logged as a re-run)")
    args = parser.parse_args()

    summary = risk_model.run(final_test=args.final_test, rerun_test=args.rerun_test)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

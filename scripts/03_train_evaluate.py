from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the QF600 LightGBM pipeline.")
    parser.add_argument("--use-gpu", action="store_true", help="Use a GPU-enabled LightGBM build.")
    parser.add_argument("--window-months", type=int, default=120, help="Rolling training window in months.")
    parser.add_argument("--fsrr-window", type=int, default=60, help="Rolling window for the FSRR t-stat filter.")
    parser.add_argument("--max-pairwise", type=int, default=50, help="Maximum number of pairwise interaction features.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from qf600.pipeline import TrainingConfig, run_training_pipeline, training_summary_lines

    result = run_training_pipeline(
        TrainingConfig(
            use_gpu=args.use_gpu,
            window_months=args.window_months,
            fsrr_window=args.fsrr_window,
            max_pairwise=args.max_pairwise,
        )
    )
    for line in training_summary_lines(result):
        print(line)


if __name__ == "__main__":
    main()

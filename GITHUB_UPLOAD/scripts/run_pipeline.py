"""Run the complete appliance energy forecasting study.

    python scripts/run_pipeline.py                # full study (recommended)
    python scripts/run_pipeline.py --fast         # skip the 147-model AIC search
    python scripts/run_pipeline.py --no-foundation

Outputs land in ``outputs/forecasts``, ``outputs/metrics`` and
``outputs/figures``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from city_power.pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--fast",
        action="store_true",
        help="skip the exhaustive SARIMA order search and use the stored order",
    )
    parser.add_argument("--no-eda", action="store_true", help="skip exploratory figures")
    parser.add_argument(
        "--no-foundation", action="store_true", help="skip the Chronos foundation model"
    )
    parser.add_argument(
        "--no-ablation", action="store_true", help="skip the feature-group ablation study"
    )
    parser.add_argument(
        "--model",
        default="xgboost",
        choices=["xgboost", "hgb", "random_forest", "ridge"],
        help="feature-based model family",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    run_pipeline(
        grid_search=not args.fast,
        with_eda=not args.no_eda,
        with_foundation=not args.no_foundation,
        with_ablation=not args.no_ablation,
        model_kind=args.model,
    )


if __name__ == "__main__":
    main()

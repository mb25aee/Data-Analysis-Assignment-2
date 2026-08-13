"""Download the Tetouan City power consumption dataset from the UCI repository.

    python scripts/download_data.py [--force]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from city_power import data  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if cached")
    args = parser.parse_args()

    data.download_raw(force=args.force)

    raw = data.load_raw()
    facts = data.describe_raw(raw)

    print("\nRaw data summary")
    for key, value in facts.items():
        print(f"  {key}: {value}")

    hourly = data.prepare_hourly()
    print(f"\nHourly table: {hourly.shape[0]} rows x {hourly.shape[1]} columns")


if __name__ == "__main__":
    main()

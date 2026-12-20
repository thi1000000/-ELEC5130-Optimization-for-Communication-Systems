"""Compare results/{dead_reckoning,drupt,optimize}/table.csv with results/reference/.

    python -m scripts.compare_reference
"""

from __future__ import annotations

import csv
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return {(r["method"], k): float(v) for r in csv.DictReader(f) for k, v in r.items() if k != "method"}


def main() -> None:
    for name in ("dead_reckoning", "drupt", "optimize"):
        new, ref = load(RES / name / "table.csv"), load(RES / "reference" / name / "table.csv")
        key, worst = max(((k, abs(new[k] - ref[k])) for k in ref), key=lambda kv: kv[1])
        print(f"{name:15s} {len(ref)} values, largest difference {worst:.4f} at {key}")


if __name__ == "__main__":
    main()

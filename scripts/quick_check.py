"""Short end-to-end reproduction: one mission, one seed, a few noise draws -> results/quick/.

    python -m scripts.quick_check                 # simulate 2 logs if missing, evaluate, compare
    python -m scripts.quick_check --mc 10         # same draws as the study: comparable with per_seed_rmse.csv

Case: lawnmower, 0.1 m/s mean current, seed 0, free cable and 1.0 kg ballast. The table is compared with
results/reference/quick_rmse.csv (--mc 2) or with the per-seed values of the full study (--mc 10).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from experiments import study

COND, SEED, MASS = "lawn_u0.1", 0, 1.0
DRUPT = "drupt_2-13_f5"                      # configuration selected by the full study for this condition
REF = Path(__file__).resolve().parents[1] / "results" / "reference"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    study.simulate(argparse.Namespace(seeds=[SEED], conds=[COND], masses=[MASS], jobs=a.jobs))
    rows = study.eval_free((COND, SEED, a.mc))[0]
    rows += [r for r in study.eval_ballast((COND, SEED, MASS, a.mc))[0] if r["method"] == DRUPT]

    ref = {}
    path = REF / ("per_seed_rmse.csv" if a.mc == 10 else "quick_rmse.csv")
    if path.exists() and a.mc in (2, 10):
        with open(path, encoding="utf-8") as f:
            ref = {r["method"]: float(r["rmse"]) for r in csv.DictReader(f)
                   if (r["cond"], int(r["seed"]), float(r["mass"])) in ((COND, SEED, 0.0), (COND, SEED, MASS))}
    out = study.RES / "quick"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "quick_rmse.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"\nHorizontal RMSE [m], {COND}, seed {SEED}, {a.mc} noise draws")
    print(f"{'method':18s} {'this run':>10s} {'reference':>10s} {'difference':>11s}")
    for r in rows:
        e = ref.get(r["method"])
        print(f"{r['method']:18s} {r['rmse']:10.4f} " + (f"{e:10.4f} {r['rmse'] - e:+11.1e}" if e is not None else ""))
    print(f"-> {out / 'quick_rmse.csv'}")


if __name__ == "__main__":
    main()

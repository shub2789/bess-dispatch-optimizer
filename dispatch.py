"""One-day, solar-only battery scheduling with an explicit energy balance."""
import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Battery:
    capacity: float = 200
    power: float = 100
    efficiency: float = 0.95  # each direction
    wear: float = 0.50       # INR per kWh delivered
    peak_weight: float = 10  # illustrative INR per kW of daily peak

    def __post_init__(self):
        values = (self.capacity, self.power, self.wear, self.peak_weight)
        if not all(np.isfinite(x) and x >= 0 for x in values):
            raise ValueError("Battery ratings and penalties must be finite and nonnegative")
        if not 0 < self.efficiency <= 1:
            raise ValueError("One-way efficiency must be in (0, 1]")


def solve(load, pv, price, battery=Battery()):
    """Optimize 24 one-hour intervals. The initial reserve is restored at midnight."""
    load, pv, price = [np.asarray(v, dtype=float) for v in (load, pv, price)]
    for v in (load, pv, price):
        if v.shape != (24,) or not np.isfinite(v).all() or (v < 0).any():
            raise ValueError("Expected 24 finite nonnegative values per series")
    surplus = np.maximum(pv - load, 0)
    deficit = np.maximum(load - pv, 0)
    b = battery
    minimum, maximum = 0.1 * b.capacity, 0.9 * b.capacity
    # Decision blocks: charge, discharge, end-of-hour stored energy, daily grid peak.
    bounds = ([(0, min(b.power, x)) for x in surplus]
              + [(0, min(b.power, x)) for x in deficit]
              + [(minimum, maximum)] * 23 + [(minimum, minimum), (0, None)])
    objective = np.r_[np.zeros(24), b.wear - price, np.zeros(24), b.peak_weight]
    balance = np.zeros((24, 73))
    rhs = np.zeros(24)
    rhs[0] = minimum
    peak = np.zeros_like(balance)
    for h in range(24):
        balance[h, [h, h + 24, h + 48]] = [-b.efficiency, 1 / b.efficiency, 1]
        if h:
            balance[h, h + 47] = -1
        peak[h, [h + 24, -1]] = -1
    solution = linprog(objective, A_ub=peak, b_ub=-deficit, A_eq=balance, b_eq=rhs,
                       bounds=bounds, method="highs")
    if not solution.success:
        raise RuntimeError(solution.message)
    charge, discharge, stored = np.split(solution.x[:-1], 3)
    grid = deficit - discharge
    curtailed = surplus - charge
    if not np.allclose(grid + pv + discharge, load + charge + curtailed, atol=1e-7, rtol=0):
        raise RuntimeError("Site power balance failed")
    change = np.diff(np.r_[minimum, stored])
    if not np.allclose(change, b.efficiency * charge - discharge / b.efficiency,
                       atol=1e-7, rtol=0):
        raise RuntimeError("Battery energy balance failed")
    plan = dict(load_kw=load, solar_kw=pv, price_inr_per_kwh=price,
                charge_kw=charge, discharge_kw=discharge, stored_kwh=stored,
                grid_kw=grid, curtailed_kw=curtailed)
    cost = grid @ price
    wear = b.wear * discharge.sum()
    summary = dict(capacity_kwh=b.capacity, peak_kw=grid.max(), grid_kwh=grid.sum(),
                   delivered_kwh=discharge.sum(), curtailed_kwh=curtailed.sum(),
                   energy_inr=cost, wear_inr=wear,
                   objective_inr=cost + wear + b.peak_weight * grid.max())
    return plan, {k: round(float(v), 4) for k, v in summary.items()}


def read_day(demand, site):
    def read(path, headers):
        with Path(path).open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if (reader.fieldnames != headers or len(rows) != 24
                    or any(None in row or None in row.values() for row in rows)):
                raise ValueError(f"Expected 24 rows with {headers} in {path}")
            return rows

    meter = read(demand, ["timestamp", "load_kw"])
    inputs = read(site, ["hour", "solar_kw", "price_inr_per_kwh"])
    stamps = [datetime.fromisoformat(r["timestamp"]) for r in meter]
    start = datetime.combine(stamps[0].date(), datetime.min.time())
    for h in range(24):
        if stamps[h] != start + timedelta(hours=h) or int(inputs[h]["hour"]) != h:
            raise ValueError("Expected ordered local hours from 00 through 23")
    return (stamps, [float(r["load_kw"]) for r in meter],
            [float(r["solar_kw"]) for r in inputs],
            [float(r["price_inr_per_kwh"]) for r in inputs])


def run(args):
    stamps, load, solar, prices = read_day(args.load, args.site)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for size in dict.fromkeys([0.0, *args.sizes]):
        battery = Battery(size, args.power, args.efficiency, args.wear, args.peak_weight)
        plan, totals = solve(load, solar, prices, battery)
        results.append(totals)
        label = str(float(size)).removesuffix(".0")
        with (args.out / f"plan_{label}.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["timestamp", *plan])
            for h, stamp in enumerate(stamps):
                writer.writerow([stamp.isoformat(), *[round(float(a[h]), 6) for a in plan.values()]])
    report = json.dumps(results, indent=2, allow_nan=False)
    (args.out / "comparison.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--load", type=Path, default=Path("data/forecast.csv"))
    cli.add_argument("--site", type=Path, default=Path("data/site.csv"))
    cli.add_argument("--out", type=Path, default=Path("out"))
    cli.add_argument("--sizes", nargs="+", type=float, default=[200, 300])
    cli.add_argument("--power", type=float, default=100)
    cli.add_argument("--efficiency", type=float, default=0.95)
    cli.add_argument("--wear", type=float, default=0.50)
    cli.add_argument("--peak-weight", type=float, default=10)
    try:
        run(cli.parse_args())
    except (ValueError, OSError, RuntimeError) as exc:
        cli.error(str(exc))

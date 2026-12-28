import tempfile
import unittest
from pathlib import Path

import numpy as np

from dispatch import Battery, read_day, solve


class DispatchTests(unittest.TestCase):
    def setUp(self):
        _, self.load, self.pv, self.price = read_day("data/forecast.csv", "data/site.csv")

    def test_solar_only(self):
        plan, totals = solve(self.load, self.pv, self.price, Battery(0))
        np.testing.assert_allclose(plan["grid_kw"], np.maximum(0, np.subtract(self.load, self.pv)))
        self.assertEqual(totals["delivered_kwh"], 0)

    def test_two_hour_analytical_solution(self):
        # 10 kWh in, 80% efficiency each way. Recover 6.4 kWh.
        plan, totals = solve([0, 10] + [0]*22, [10] + [0]*23, [5]*24, Battery(20, 10, 0.8))
        self.assertAlmostEqual(plan["charge_kw"][0], 10)
        self.assertAlmostEqual(plan["discharge_kw"][1], 6.4)
        self.assertAlmostEqual(totals["grid_kwh"], 3.6)

    def test_cost_preference(self):
        plan, _ = solve([0, 10, 10] + [0]*21, [10] + [0]*23, [1, 2, 9] + [1]*21,
                        Battery(20, 10, 1, 0, 0))
        self.assertAlmostEqual(plan["discharge_kw"][2], 10)

    def test_expensive_wear(self):
        _, totals = solve(self.load, self.pv, self.price, Battery(wear=20, peak_weight=0))
        self.assertEqual(totals["delivered_kwh"], 0)

    def test_no_solar(self):
        _, totals = solve(self.load, [0]*24, self.price)
        self.assertEqual(totals["delivered_kwh"], 0)

    def test_random_feasibility(self):
        rng = np.random.default_rng(9)
        for _ in range(25):
            load, pv, price = rng.uniform(0, 100, (3, 24))
            plan, _ = solve(load, pv, price, Battery(60, 17, 0.9))
            c, d, s = (plan[k] for k in ("charge_kw", "discharge_kw", "stored_kwh"))
            grid, spill = plan["grid_kw"], plan["curtailed_kw"]
            self.assertTrue(np.all(np.minimum(grid, spill) >= -1e-7))
            self.assertTrue(np.all((s >= 6-1e-7) & (s <= 54+1e-7)))
            self.assertAlmostEqual(s[-1], 6)
            self.assertLessEqual(np.max(c + d), 17.000001)
            np.testing.assert_allclose(c * d, 0, atol=1e-7)
            np.testing.assert_allclose(s, 6 + np.cumsum(c * .9 - d / .9), atol=1e-7)
            np.testing.assert_allclose(load + spill + c, grid + pv + d, atol=1e-7)
            self.assertLessEqual(grid @ price + d.sum() * .5 + grid.max() * 10,
                                 np.maximum(load-pv, 0) @ price + np.maximum(load-pv, 0).max()*10 + 1e-6)

    def test_bad_parameters(self):
        for kwargs in [dict(capacity=-1), dict(efficiency=0), dict(efficiency=1.01),
                       dict(power=np.nan), dict(wear=-2), dict(peak_weight=np.inf)]:
            with self.assertRaises(ValueError):
                Battery(**kwargs)

    def test_bad_series(self):
        for data in [[1]*23, [np.nan]*24, [-1]*24, [1]*25]:
            with self.assertRaises(ValueError):
                solve(data, self.pv, self.price)

    def test_misaligned_hours(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demand.csv"
            path.write_text(Path("data/forecast.csv").read_text().replace("T01:", "T00:"))
            with self.assertRaises(ValueError):
                read_day(path, "data/site.csv")

import datetime as dt
import math
import random
import unittest

from yubi_bond.cashflows import build_cashflows
from yubi_bond.curve import ZeroCurve, dirty_from_curve, z_spread
from yubi_bond.elasticity import LogitDemand, calibrate_logit, yield_elasticity

from .helpers import SETTLE, random_termsheet

V = dt.date(2026, 6, 30)


class CurveTests(unittest.TestCase):
    def setUp(self):
        self.tenors = [0.5, 1, 2, 3, 5, 7, 10, 20]
        self.par = [0.060, 0.0615, 0.0640, 0.0655, 0.0680, 0.0695, 0.0710, 0.0725]
        self.curve = ZeroCurve.bootstrap_par(V, self.tenors, self.par, freq=2)

    def test_bootstrap_reprices_par_instruments(self):
        for T, c in zip(self.tenors, self.par):
            n = round(T * 2)
            pv = sum(c / 2 * self.curve.df(j / 2) for j in range(1, n + 1)) + self.curve.df(T)
            self.assertAlmostEqual(pv, 1.0, 12)

    def test_df_properties(self):
        self.assertEqual(self.curve.df(0.0), 1.0)
        ts = [0.1 * i for i in range(1, 400)]
        dfs = [self.curve.df(t) for t in ts]
        self.assertTrue(all(a > b for a, b in zip(dfs, dfs[1:])))        # positive rates => decreasing DF
        self.assertTrue(all(0 < x < 1 for x in dfs))

    def test_interpolation_hits_nodes_and_extrapolates(self):
        for T in self.tenors:
            self.assertAlmostEqual(self.curve.zero_rate(T), -self.curve.ln_df(T) / T, 14)
        self.assertGreater(self.curve.df(25.0), 0.0)
        self.assertLess(self.curve.df(25.0), self.curve.df(20.0))

    def test_parallel_shift_moves_price_the_right_way(self):
        rng = random.Random(6)
        for i in range(200):
            c = build_cashflows(random_termsheet(rng, i), SETTLE)
            base = dirty_from_curve(c, self.curve)
            self.assertGreater(base, dirty_from_curve(c, self.curve.shifted(0.01)))
            self.assertLess(base, dirty_from_curve(c, self.curve.shifted(-0.01)))

    def test_zspread_roundtrip(self):
        rng = random.Random(7)
        for i in range(200):
            c = build_cashflows(random_termsheet(rng, i), SETTLE)
            z = rng.uniform(-0.01, 0.08)
            p = dirty_from_curve(c, self.curve, z)
            self.assertAlmostEqual(z_spread(c, self.curve, p), z, 10)

    def test_zero_spread_zero_rate_curve_returns_sum_of_cashflows(self):
        flat0 = ZeroCurve(V, [1.0, 30.0], [0.0, 0.0])
        c = build_cashflows(random_termsheet(random.Random(8), 0), SETTLE)
        self.assertAlmostEqual(dirty_from_curve(c, flat0), sum(c.amounts), delta=1e-12 * sum(c.amounts))

    def test_invalid_curve_inputs(self):
        with self.assertRaises(ValueError):
            ZeroCurve(V, [2.0, 1.0], [0.05, 0.05])
        with self.assertRaises(ValueError):
            ZeroCurve.bootstrap_par(V, [0.75], [0.05], freq=2)


class ElasticityTests(unittest.TestCase):
    def test_elasticity_negative_and_matches_finite_difference(self):
        m = LogitDemand(a=-8.0, b=0.08, capacity=1000.0)
        for p in (60, 80, 100, 120):
            h = 1e-5
            fd = (m.quantity(p + h) - m.quantity(p - h)) / (2 * h) * p / m.quantity(p)
            self.assertAlmostEqual(m.elasticity(p), fd, 6)
            self.assertLess(m.elasticity(p), 0)

    def test_calibration_recovers_parameters_noiseless(self):
        truth = LogitDemand(a=-9.0, b=0.09, capacity=500.0)
        ps = [80 + i for i in range(40)]
        fit = calibrate_logit(ps, [truth.quantity(p) for p in ps], 500.0)
        self.assertAlmostEqual(fit.a, truth.a, 9)
        self.assertAlmostEqual(fit.b, truth.b, 9)

    def test_calibration_with_noise_is_statistically_close(self):
        rng = random.Random(9)
        truth = LogitDemand(a=-9.0, b=0.09, capacity=500.0)
        ps = [80 + 0.5 * i for i in range(80)]
        qs = [truth.quantity(p) * math.exp(rng.gauss(0, 0.02)) for p in ps]
        self.assertLess(abs(calibrate_logit(ps, qs, 500.0).b - truth.b) / truth.b, 0.05)

    def test_revenue_maximiser_has_unit_elasticity(self):
        m = LogitDemand(a=-9.5, b=0.09, capacity=500.0)
        p = m.revenue_max_price()
        self.assertAlmostEqual(m.elasticity(p), -1.0, 9)
        rev = lambda x: x * m.quantity(x)
        self.assertGreaterEqual(rev(p), rev(p * 1.01))
        self.assertGreaterEqual(rev(p), rev(p * 0.99))

    def test_calibration_input_validation(self):
        with self.assertRaises(ValueError):
            calibrate_logit([1.0], [1.0], 10.0)
        with self.assertRaises(ValueError):
            calibrate_logit([1.0, 2.0], [0.0, 5.0], 10.0)       # q must be strictly inside (0, capacity)
        with self.assertRaises(ValueError):
            calibrate_logit([1.0, 1.0], [3.0, 4.0], 10.0)

    def test_yield_elasticity_sign(self):
        self.assertGreater(yield_elasticity(-3.0, 5.0, 0.07), 0)    # higher yield => lower price => lower demand... e_P<0, dP/dy<0 => e_y>0


if __name__ == "__main__":
    unittest.main()

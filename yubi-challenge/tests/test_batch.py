import random
import unittest

import numpy as np

from yubi_bond import batch as B
from yubi_bond.cashflows import build_cashflows
from yubi_bond.datagen import generate_termsheets, generate_yields
from yubi_bond.pricing import dirty_from_yield, risk, yield_from_dirty

from .helpers import SETTLE, random_termsheet


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sheets = generate_termsheets(3000, seed=21, valuation=SETTLE)
        cls.y = generate_yields(cls.sheets, seed=22, valuation=SETTLE)
        cls.b = B.compile_batch(cls.sheets, SETTLE)

    def test_price_parity_with_scalar(self):
        v = B.dirty_price(self.b, self.y)
        s = np.array([dirty_from_yield(build_cashflows(t, SETTLE), float(y)) for t, y in zip(self.sheets, self.y)])
        self.assertLess(np.max(np.abs(v - s) / s), 1e-13)

    def test_risk_parity_with_scalar(self):
        r = B.risk(self.b, self.y)
        for i in range(0, 3000, 37):
            sr = risk(build_cashflows(self.sheets[i], SETTLE), float(self.y[i]))
            self.assertAlmostEqual(r["modified_duration"][i], sr.modified_duration, 10)
            self.assertAlmostEqual(r["convexity"][i], sr.convexity, 8)
            self.assertAlmostEqual(r["dv01"][i], sr.dv01, delta=1e-10 * abs(sr.dv01) + 1e-12)

    def test_yield_roundtrip_and_scalar_solver_agree(self):
        d = B.dirty_price(self.b, self.y)
        ys, ok = B.solve_yield(self.b, d)
        self.assertTrue(ok.all())
        self.assertLess(np.max(np.abs(ys - self.y)), 1e-11)
        for i in range(0, 3000, 101):
            self.assertAlmostEqual(ys[i], yield_from_dirty(build_cashflows(self.sheets[i], SETTLE), float(d[i])), 11)

    def test_bitwise_determinism(self):
        a = B.dirty_price(self.b, self.y)
        b2 = B.dirty_price(B.compile_batch(self.sheets, SETTLE), self.y)
        self.assertTrue(np.array_equal(a, b2))
        s1, _ = B.solve_yield(self.b, a)
        s2, _ = B.solve_yield(self.b, a)
        self.assertTrue(np.array_equal(s1, s2))

    def test_batch_order_invariance(self):
        perm = np.random.default_rng(0).permutation(len(self.sheets))
        pb = B.compile_batch([self.sheets[i] for i in perm], SETTLE)
        a = B.dirty_price(self.b, self.y)
        c = B.dirty_price(pb, self.y[perm])
        self.assertTrue(np.array_equal(a[perm], c))      # same bond => same bits wherever it sits in the batch

    def test_unsolvable_targets_flagged_not_raised(self):
        d = B.dirty_price(self.b, self.y).copy()
        d[3], d[5], d[7] = -1.0, 0.0, 1e30
        ys, ok = B.solve_yield(self.b, d)
        self.assertFalse(ok[3] or ok[5] or ok[7])
        self.assertTrue(np.isnan(ys[[3, 5, 7]]).all())
        self.assertTrue(ok[[0, 1, 2, 4, 6]].all())       # neighbours unaffected

    def test_monotone_in_yield(self):
        lo = B.dirty_price(self.b, self.y)
        hi = B.dirty_price(self.b, self.y + 0.01)
        self.assertTrue((hi < lo).all())

    def test_parallel_compile_identical_to_serial(self):
        par = B.compile_batch(self.sheets, SETTLE, workers=2, chunk=700)
        for f in ("freq", "face", "accrued", "cf", "ex", "starts", "idx"):
            self.assertTrue(np.array_equal(getattr(par, f), getattr(self.b, f)), f)
        self.assertEqual(par.ids, self.b.ids)

    def test_single_bond_batch(self):
        rng = random.Random(5)
        ts = random_termsheet(rng, 0)
        bb = B.compile_batch([ts], SETTLE)
        ref = dirty_from_yield(build_cashflows(ts, SETTLE), 0.07)
        self.assertAlmostEqual(B.dirty_price(bb, np.array([0.07]))[0], ref, delta=1e-13 * ref)   # relative: face up to 1e7
        ys, ok = B.solve_yield(bb, B.dirty_price(bb, np.array([0.07])))
        self.assertAlmostEqual(ys[0], 0.07, 11)

    def test_clean_per100_consistent(self):
        c = B.clean_per100(self.b, self.y)
        d = B.dirty_price(self.b, self.y)
        np.testing.assert_allclose(c, 100 * (d - self.b.accrued) / self.b.face)


if __name__ == "__main__":
    unittest.main()

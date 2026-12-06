"""Independent-reference and robustness tests.

* Published Excel PRICE / YIELD documentation examples (30/360 US, basis 0).
* A from-scratch textbook (Excel-style) PRICE implementation, checked on random regular bonds.
* Robustness: NaN/inf inputs, redemption != 100, near-maturity, very short bonds, documented gap rule.
"""
import datetime as dt
import random
import unittest

import numpy as np

from yubi_bond import batch as B
from yubi_bond.calendars import BusinessDayConvention as BDC, Calendar, add_months
from yubi_bond.cashflows import build_cashflows
from yubi_bond.daycount import DayCount as D, days_30_360_us
from yubi_bond.pricing import dirty_from_yield, price_from_yield, yield_from_clean, yield_from_dirty
from yubi_bond.termsheet import TermSheet

d = dt.date


def ts(coupon, freq, issue, mat, dc=D.THIRTY_360_US, **kw):
    return TermSheet("T", 100.0, coupon, freq, issue, mat, dc, BDC.UNADJUSTED, Calendar(), **kw)


class ExcelReference(unittest.TestCase):
    def test_excel_price_documentation_example(self):
        # Microsoft docs: PRICE(15-Feb-2008, 15-Nov-2017, 5.75%, 6.5%, 100, 2, 0) = 94.63436162
        r = price_from_yield(ts(0.0575, 2, d(2007, 11, 15), d(2017, 11, 15)), d(2008, 2, 15), 0.065)
        self.assertAlmostEqual(r.clean_per100, 94.63436162, 7)

    def test_excel_yield_documentation_example(self):
        # Microsoft docs: YIELD(15-Feb-2008, 15-Nov-2016, 5.75%, 95.04287, 100, 2, 0) = 0.065 (6.5%)
        c = build_cashflows(ts(0.0575, 2, d(2007, 11, 15), d(2016, 11, 15)), d(2008, 2, 15))
        self.assertAlmostEqual(yield_from_clean(c, 95.04287), 0.065, 7)

    def test_textbook_price_formula_on_random_regular_bonds(self):
        """Excel PRICE (basis 0) re-implemented independently from explicit coupon dates."""
        rng = random.Random(77)
        for _ in range(600):
            f = rng.choice([1, 2, 4, 12])
            step = 12 // f
            n = rng.randint(2, 40)
            issue = d(2015, rng.randint(1, 12), rng.randint(1, 27))   # <=27: avoids the EOM rule (engine rolls Feb-28 maturities)
            dates = [add_months(issue, step * k, anchor_day=issue.day) for k in range(n + 1)]
            k = rng.randint(0, n - 1)                       # settlement inside period k
            prev, nxt = dates[k], dates[k + 1]
            settle = prev + dt.timedelta(days=rng.randint(0, (nxt - prev).days - 1))
            c, y = rng.uniform(0.0, 0.12), rng.uniform(0.0, 0.2)
            N = n - k                                       # remaining coupons
            E = 360.0 / f
            A = days_30_360_us(prev, settle)
            DSC = E - A
            cpn = 100.0 * c / f
            x = 1.0 + y / f
            dirty = 100.0 / x ** (N - 1 + DSC / E) + sum(cpn / x ** (j - 1 + DSC / E) for j in range(1, N + 1))
            clean_ref = dirty - cpn * A / E
            got = price_from_yield(ts(c, f, issue, dates[-1]), settle, y)
            self.assertAlmostEqual(got.clean_per100, clean_ref, 9)
            self.assertAlmostEqual(got.accrued, cpn * A / E, 9)


class Robustness(unittest.TestCase):
    def setUp(self):
        t = ts(0.05, 2, d(2026, 1, 15), d(2030, 1, 15))
        self.batch = B.compile_batch([t, t, t], d(2026, 6, 30))

    def test_nan_and_inf_yields_do_not_raise_or_contaminate(self):
        out = B.dirty_price(self.batch, np.array([np.nan, 0.05, np.inf]))
        self.assertTrue(np.isnan(out[0]))
        self.assertTrue(np.isfinite(out[1]) and out[1] > 0)
        self.assertEqual(out[2], 0.0)                       # infinite yield => zero present value

    def test_nan_and_inf_targets_flagged_in_solver(self):
        ys, ok = B.solve_yield(self.batch, np.array([np.nan, 100.0, np.inf]))
        self.assertEqual(list(ok), [False, True, False])
        self.assertTrue(np.isnan(ys[0]) and np.isnan(ys[2]) and np.isfinite(ys[1]))

    def test_redemption_premium(self):
        c = build_cashflows(ts(0.04, 1, d(2026, 6, 30), d(2029, 6, 30), redemption=110.0), d(2026, 6, 30))
        self.assertEqual(c.amounts, (4.0, 4.0, 114.0))
        y = 0.05
        self.assertAlmostEqual(yield_from_dirty(c, dirty_from_yield(c, y)), y, 10)

    def test_settlement_one_day_before_maturity(self):
        t = ts(0.06, 2, d(2025, 12, 31), d(2026, 12, 31), dc=D.ACT_365F)
        c = build_cashflows(t, d(2026, 12, 30))
        self.assertEqual(len(c.amounts), 1)
        self.assertTrue(0.0 < c.exponents[0] < 0.01)
        self.assertGreater(c.accrued, 0.9 * 100 * 0.06 / 2)  # almost a full coupon accrued
        self.assertAlmostEqual(yield_from_dirty(c, dirty_from_yield(c, 0.07)), 0.07, 8)

    def test_yield_undefined_when_no_time_remains_under_day_count(self):
        # 30/360 US counts 2026-12-30 -> 2026-12-31 as zero days: price cannot depend on yield
        t = ts(0.06, 2, d(2025, 12, 31), d(2026, 12, 31))
        c = build_cashflows(t, d(2026, 12, 30))
        self.assertEqual(c.exponents[0], 0.0)
        with self.assertRaises(ValueError):
            yield_from_dirty(c, dirty_from_yield(c, 0.07))
        bb = B.compile_batch([t], d(2026, 12, 30))
        ys, ok = B.solve_yield(bb, B.dirty_price(bb, np.array([0.07])))
        self.assertFalse(ok[0])
        self.assertTrue(np.isnan(ys[0]))

    def test_very_short_bond(self):
        t = ts(0.08, 12, d(2026, 6, 20), d(2026, 7, 5))      # 15-day bond
        c = build_cashflows(t, d(2026, 6, 25))
        y = 0.09
        self.assertAlmostEqual(yield_from_dirty(c, dirty_from_yield(c, y)), y, 8)
        self.assertGreater(sum(c.amounts), 100.0)

    def test_gap_between_unadjusted_end_and_adjusted_payment_is_documented_behaviour(self):
        """2026-08-15 is a Saturday: pay date moves to Monday 17th. Settling on Sunday the 16th is after the
        *unadjusted* accrual end, so that coupon is treated as paid (street convention) and accrual restarts."""
        cal = Calendar()
        t = TermSheet("G", 100.0, 0.06, 2, d(2025, 2, 15), d(2030, 2, 15), D.THIRTY_360_US, BDC.FOLLOWING, cal)
        self.assertEqual(d(2026, 8, 15).weekday(), 5)
        c = build_cashflows(t, d(2026, 8, 16))
        self.assertEqual(c.pay_dates[0], d(2027, 2, 15))              # next period (Mon), not the missed Aug coupon
        self.assertAlmostEqual(c.accrued, 100 * 0.06 * 1 / 360, 12)   # one day into the new period

    def test_invalid_batch_inputs(self):
        with self.assertRaises(ValueError):                  # one bad bond fails loudly at compile time
            B.compile_batch([ts(0.05, 2, d(2026, 1, 15), d(2026, 6, 1))], d(2026, 6, 30))


if __name__ == "__main__":
    unittest.main()

import datetime as dt
import random
import unittest
from decimal import Decimal

from yubi_bond.calendars import BusinessDayConvention as BDC, Calendar
from yubi_bond.cashflows import build_cashflows
from yubi_bond.daycount import DayCount as D
from yubi_bond.pricing import (dirty_from_yield, dirty_from_yield_decimal, price_from_yield, price_result,
                               risk, yield_from_clean, yield_from_dirty)
from yubi_bond.termsheet import TermSheet

from .helpers import SETTLE, random_termsheet

d = dt.date


def plain(coupon=0.08, freq=1, issue=d(2023, 6, 30), mat=d(2029, 6, 30), dc=D.THIRTY_360_US, **kw):
    return TermSheet("T", kw.pop("face", 100.0), coupon, freq, issue, mat, dc, BDC.UNADJUSTED, Calendar(), **kw)


class KnownValues(unittest.TestCase):
    def test_textbook_example(self):
        # 8% annual, 3y, yield 10%: 8/1.1 + 8/1.1^2 + 108/1.1^3
        r = price_from_yield(plain(), SETTLE, 0.10)
        self.assertAlmostEqual(r.clean_per100, 8 / 1.1 + 8 / 1.21 + 108 / 1.331, 12)
        self.assertEqual(r.accrued, 0.0)

    def test_zero_coupon_closed_form(self):
        ts = plain(coupon=0.0, freq=2, issue=d(2024, 6, 30), mat=d(2031, 6, 30))
        r = price_from_yield(ts, SETTLE, 0.07)
        self.assertAlmostEqual(r.dirty, 100.0 / (1.035 ** 10), 10)

    def test_mid_period_accrued_30_360(self):
        ts = plain(coupon=0.06, freq=2, issue=d(2024, 1, 15), mat=d(2030, 1, 15))
        r = price_from_yield(ts, d(2026, 4, 15), 0.06)         # 3 months into the Jan-Jul period
        self.assertAlmostEqual(r.accrued, 100 * 0.06 * 90 / 360, 12)
        self.assertAlmostEqual(r.dirty, r.clean + r.accrued, 12)

    def test_accrued_act365f(self):
        ts = plain(coupon=0.05, freq=2, issue=d(2024, 1, 15), mat=d(2030, 1, 15), dc=D.ACT_365F)
        r = price_from_yield(ts, d(2026, 3, 1), 0.05)          # 45 days after 2026-01-15
        self.assertAlmostEqual(r.accrued, 100 * 0.05 * 45 / 365, 12)

    def test_settlement_on_coupon_date_has_zero_accrued(self):
        r = price_from_yield(plain(freq=2), d(2026, 6, 30), 0.05)
        self.assertEqual(r.accrued, 0.0)

    def test_amortising_cashflows_sum(self):
        ts = plain(coupon=0.0, freq=1, issue=SETTLE, mat=d(2029, 6, 30), amortization=(0.25, 0.25))
        c = build_cashflows(ts, SETTLE)
        self.assertEqual(c.amounts, (25.0, 25.0, 50.0))        # all principal returned, no coupons
        # settling after the first repayment: outstanding principal drops, coupon accrues on the balance
        ts2 = plain(coupon=0.08, freq=1, issue=SETTLE, mat=d(2029, 6, 30), amortization=(0.25, 0.25))
        c2 = build_cashflows(ts2, d(2027, 6, 30))
        self.assertEqual(c2.outstanding, 75.0)
        self.assertAlmostEqual(c2.amounts[0], 75 * 0.08 + 25, 12)


class Invariants(unittest.TestCase):
    N = 1500

    def test_par_bond_prices_at_100(self):
        rng = random.Random(10)
        for i in range(self.N):
            dc = rng.choice([D.THIRTY_360_US, D.THIRTY_E_360, D.ACT_ACT_ICMA])
            f = rng.choice([1, 2, 4, 12])
            # settle on a coupon date: issue = settle - k periods, regular schedule
            years = rng.randint(1, 15)
            issue = d(2020, 3, 15)
            settle = d(2020 + rng.randint(0, 2), 3, 15)          # Mar 15 is a coupon date for every freq
            mat = d(2020 + years + 3, 3, 15)
            c = round(rng.uniform(0.01, 0.12), 4)
            ts = TermSheet("P", 100.0, c, f, issue, mat, dc, BDC.UNADJUSTED, Calendar())
            r = price_from_yield(ts, settle, c)
            self.assertAlmostEqual(r.clean_per100, 100.0, 9, (dc, f, c))

    def test_price_decreases_with_yield(self):
        rng = random.Random(11)
        for i in range(self.N):
            c = build_cashflows(random_termsheet(rng, i), SETTLE)
            ys = sorted(rng.uniform(-0.01, 0.3) for _ in range(5))
            ps = [dirty_from_yield(c, y) for y in ys]
            self.assertTrue(all(a > b for a, b in zip(ps, ps[1:])))

    def test_price_yield_roundtrip(self):
        rng = random.Random(12)
        worst = 0.0
        for i in range(self.N):
            c = build_cashflows(random_termsheet(rng, i), SETTLE)
            y = rng.uniform(-0.02, 0.35)
            worst = max(worst, abs(yield_from_dirty(c, dirty_from_yield(c, y)) - y))
        self.assertLess(worst, 1e-10)

    def test_clean_plus_accrued_equals_dirty_and_clean_roundtrip(self):
        rng = random.Random(13)
        for i in range(self.N):
            c = build_cashflows(random_termsheet(rng, i), SETTLE)
            y = rng.uniform(0.0, 0.2)
            r = price_result(c, y)
            self.assertAlmostEqual(r.dirty, r.clean + r.accrued, delta=1e-12 * r.dirty)
            self.assertAlmostEqual(yield_from_clean(c, r.clean), y, 9)
            self.assertGreaterEqual(r.accrued, 0.0)

    def test_accrued_bounded_by_period_coupon(self):
        rng = random.Random(14)
        for i in range(self.N):
            ts = random_termsheet(rng, i, amortization=())
            c = build_cashflows(ts, SETTLE)
            # accrued never exceeds the next coupon (excluding principal on the last period)
            nxt = c.amounts[0] - (ts.face * ts.redemption / 100 if len(c.amounts) == 1 else 0.0)
            self.assertLessEqual(c.accrued, nxt + 1e-9)

    def test_risk_matches_finite_differences(self):
        # bumps evaluated with the 60-digit Decimal pricer, so FD round-off is negligible
        rng = random.Random(15)
        h = 1e-6
        for i in range(200):
            c = build_cashflows(random_termsheet(rng, i), SETTLE)
            y = rng.uniform(0.01, 0.15)
            p0, pu, pd = (dirty_from_yield_decimal(c, y + s) for s in (0, h, -h))
            rk = risk(c, y)
            fd_mod = float(-(pu - pd) / (2 * Decimal(h)) / p0)
            fd_conv = float((pu - 2 * p0 + pd) / Decimal(h) ** 2 / p0)
            self.assertLess(abs(rk.modified_duration - fd_mod) / fd_mod, 1e-8)
            self.assertLess(abs(rk.convexity - fd_conv) / fd_conv, 1e-6)
            self.assertAlmostEqual(rk.dv01, float(p0) * rk.modified_duration * 1e-4, delta=1e-9 * float(p0))
            self.assertGreater(rk.dv01, 0)
            self.assertAlmostEqual(rk.macaulay_duration, rk.modified_duration * (1 + y / c.freq), 12)

    def test_zero_coupon_duration_equals_maturity(self):
        ts = plain(coupon=0.0, freq=1, issue=d(2024, 6, 30), mat=d(2036, 6, 30))
        c = build_cashflows(ts, SETTLE)
        self.assertAlmostEqual(risk(c, 0.07).macaulay_duration, 10.0, 10)

    def test_decimal_parity(self):
        rng = random.Random(16)
        for i in range(300):
            c = build_cashflows(random_termsheet(rng, i), SETTLE)
            y = rng.uniform(-0.01, 0.25)
            ref = float(dirty_from_yield_decimal(c, y))
            self.assertLess(abs(dirty_from_yield(c, y) - ref) / ref, 1e-12)

    def test_determinism(self):
        rng = random.Random(17)
        ts = random_termsheet(rng, 0)
        a = [dirty_from_yield(build_cashflows(ts, SETTLE), 0.0731) for _ in range(5)]
        self.assertEqual(len(set(a)), 1)                        # bitwise identical

    def test_clean_price_continuous_across_coupon_date(self):
        ts = plain(coupon=0.06, freq=2, issue=d(2020, 1, 15), mat=d(2035, 1, 15))
        before = price_from_yield(ts, d(2026, 7, 14), 0.06).clean_per100
        after = price_from_yield(ts, d(2026, 7, 15), 0.06).clean_per100
        self.assertLess(abs(before - after), 0.01)

    def test_cashflow_conservation_without_amortisation(self):
        rng = random.Random(18)
        for i in range(500):
            ts = random_termsheet(rng, i, coupon_rate=0.0, amortization=())
            self.assertAlmostEqual(sum(build_cashflows(ts, SETTLE).amounts), ts.face, 6)


class EdgeCases(unittest.TestCase):
    def test_single_remaining_cashflow(self):
        ts = plain(coupon=0.05, freq=2, issue=d(2026, 1, 15), mat=d(2026, 7, 15))
        c = build_cashflows(ts, SETTLE)
        self.assertEqual(len(c.amounts), 1)
        y = yield_from_dirty(c, 101.0)
        self.assertAlmostEqual(dirty_from_yield(c, y), 101.0, 10)

    def test_negative_yield(self):
        c = build_cashflows(plain(), SETTLE)
        self.assertGreater(dirty_from_yield(c, -0.01), dirty_from_yield(c, 0.0))
        self.assertAlmostEqual(yield_from_dirty(c, dirty_from_yield(c, -0.01)), -0.01, 10)

    def test_extreme_yields(self):
        c = build_cashflows(plain(freq=12), SETTLE)
        for y in (-0.4, 0.0, 1.0, 4.0):
            self.assertAlmostEqual(yield_from_dirty(c, dirty_from_yield(c, y)), y, 8)

    def test_invalid_states_raise(self):
        with self.assertRaises(ValueError):
            build_cashflows(plain(mat=d(2026, 6, 30)), SETTLE)             # matured
        with self.assertRaises(ValueError):
            build_cashflows(plain(issue=d(2027, 1, 1), mat=d(2030, 1, 1)), SETTLE)   # not yet issued
        c = build_cashflows(plain(), SETTLE)
        with self.assertRaises(ValueError):
            dirty_from_yield(c, -1.5)
        with self.assertRaises(ValueError):
            yield_from_dirty(c, 1e9)                                         # unattainable price
        with self.assertRaises(ValueError):
            yield_from_dirty(c, -5.0)

    def test_termsheet_validation(self):
        for kw in (dict(face=0.0), dict(freq=3), dict(coupon=-0.01), dict(amortization=(0.7, 0.7)),
                   dict(mat=d(2020, 1, 1))):
            with self.assertRaises(ValueError, msg=str(kw)):
                plain(**kw)

    def test_leap_day_and_month_end_maturity(self):
        ts = TermSheet("L", 100.0, 0.07, 2, d(2024, 2, 29), d(2030, 2, 28), D.ACT_ACT_ISDA, BDC.MODIFIED_FOLLOWING,
                       Calendar.named("IN-ILLUSTRATIVE"), eom=True)
        c = build_cashflows(ts, d(2026, 8, 15))
        self.assertGreater(c.accrued, 0)
        y = 0.065
        self.assertAlmostEqual(yield_from_dirty(c, dirty_from_yield(c, y)), y, 10)

    def test_stub_accrual_uses_reference_period_icma(self):
        ts = plain(coupon=0.06, freq=2, issue=d(2026, 3, 1), mat=d(2030, 1, 15), dc=D.ACT_ACT_ICMA)
        c = build_cashflows(ts, d(2026, 5, 1))
        # first coupon covers 2026-03-01..2026-07-15 = 136 days of a 181-day reference period (2026-01-15..07-15)
        self.assertAlmostEqual(c.amounts[0], 100 * 0.06 * 136 / (2 * 181), 10)
        self.assertAlmostEqual(c.accrued, 100 * 0.06 * 61 / (2 * 181), 10)


if __name__ == "__main__":
    unittest.main()

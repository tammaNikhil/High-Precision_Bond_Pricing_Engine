import datetime as dt
import random
import unittest

from yubi_bond.calendars import BusinessDayConvention as BDC, Calendar, add_months
from yubi_bond.schedule import generate_schedule

d = dt.date
WE = Calendar()


class CalendarTests(unittest.TestCase):
    def test_adjustments(self):
        sat = d(2024, 6, 29)
        self.assertEqual(WE.adjust(sat, BDC.FOLLOWING), d(2024, 7, 1))
        self.assertEqual(WE.adjust(sat, BDC.MODIFIED_FOLLOWING), d(2024, 6, 28))   # would cross month end
        self.assertEqual(WE.adjust(sat, BDC.PRECEDING), d(2024, 6, 28))
        self.assertEqual(WE.adjust(d(2024, 6, 1), BDC.MODIFIED_PRECEDING), d(2024, 6, 3))  # would cross month start
        self.assertEqual(WE.adjust(sat, BDC.UNADJUSTED), sat)

    def test_holiday_chain(self):
        cal = Calendar("X", holidays=frozenset({d(2024, 7, 1), d(2024, 7, 2)}))
        self.assertEqual(cal.adjust(d(2024, 6, 29), BDC.FOLLOWING), d(2024, 7, 3))

    def test_adjust_properties(self):
        rng = random.Random(3)
        cal = Calendar.named("IN-ILLUSTRATIVE")
        for _ in range(3000):
            x = d(2020, 1, 1) + dt.timedelta(days=rng.randint(0, 3000))
            for bdc in BDC:
                r = cal.adjust(x, bdc)
                if bdc is not BDC.UNADJUSTED:
                    self.assertTrue(cal.is_business_day(r))
                    self.assertEqual(cal.adjust(r, bdc), r)              # idempotent
                    self.assertLessEqual(abs((r - x).days), 10)
                if bdc in (BDC.MODIFIED_FOLLOWING, BDC.MODIFIED_PRECEDING):
                    self.assertEqual(r.month, x.month)

    def test_add_months(self):
        self.assertEqual(add_months(d(2024, 1, 31), 1), d(2024, 2, 29))
        self.assertEqual(add_months(d(2024, 1, 31), 1, eom=True), d(2024, 2, 29))
        self.assertEqual(add_months(d(2024, 8, 31), -6, anchor_day=31), d(2024, 2, 29))
        self.assertEqual(add_months(d(2024, 2, 29), 12, eom=True), d(2025, 2, 28))


class ScheduleTests(unittest.TestCase):
    def test_regular_semiannual(self):
        p = generate_schedule(d(2024, 1, 15), d(2026, 1, 15), 2, WE, BDC.UNADJUSTED)
        self.assertEqual([x.end for x in p], [d(2024, 7, 15), d(2025, 1, 15), d(2025, 7, 15), d(2026, 1, 15)])
        self.assertEqual(p[0].start, d(2024, 1, 15))

    def test_short_first_stub(self):
        p = generate_schedule(d(2024, 3, 1), d(2026, 1, 15), 2, WE, BDC.UNADJUSTED)
        self.assertEqual(p[0].start, d(2024, 3, 1))
        self.assertEqual(p[0].end, d(2024, 7, 15))
        self.assertEqual(p[0].ref_start, d(2024, 1, 15))           # notional regular period for ICMA
        self.assertEqual(p[0].ref_end, d(2024, 7, 15))

    def test_eom_maturity_stays_month_end(self):
        p = generate_schedule(d(2023, 8, 31), d(2026, 2, 28), 2, WE, BDC.UNADJUSTED, eom=True)
        for x in p:
            self.assertEqual((x.end + dt.timedelta(days=1)).day, 1, x.end)

    def test_no_eom_keeps_day(self):
        p = generate_schedule(d(2023, 8, 30), d(2026, 2, 28), 2, WE, BDC.UNADJUSTED, eom=False)
        self.assertEqual({x.end.day for x in p[:-1]}, {28})

    def test_invariants_random(self):
        rng = random.Random(4)
        for _ in range(3000):
            issue = d(2015, 1, 1) + dt.timedelta(days=rng.randint(0, 3000))
            mat = issue + dt.timedelta(days=rng.randint(1, 12000))
            freq = rng.choice([1, 2, 4, 12])
            p = generate_schedule(issue, mat, freq, WE, rng.choice(list(BDC)), eom=rng.random() < 0.5)
            self.assertEqual(p[0].start, issue)
            self.assertEqual(p[-1].end, mat)
            for a, b in zip(p, p[1:]):
                self.assertEqual(a.end, b.start)               # contiguous, no gaps/overlaps
            for x in p:
                self.assertLess(x.start, x.end)
                self.assertLessEqual(x.ref_start, x.start)
                self.assertGreaterEqual((x.end - x.ref_start).days, (x.end - x.start).days)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            generate_schedule(d(2024, 1, 1), d(2024, 1, 1), 2, WE, BDC.FOLLOWING)
        with self.assertRaises(ValueError):
            generate_schedule(d(2024, 1, 1), d(2025, 1, 1), 3, WE, BDC.FOLLOWING)


if __name__ == "__main__":
    unittest.main()

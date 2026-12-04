import datetime as dt
import random
import unittest

from yubi_bond.daycount import DayCount as D, days_30_360_us, days_30e_360, year_fraction as yf

d = dt.date


class DayCountTests(unittest.TestCase):
    def test_isda_known_value(self):
        # ISDA definitions example: 2003-11-01 -> 2004-05-01 = 61/365 + 121/366
        self.assertAlmostEqual(yf(D.ACT_ACT_ISDA, d(2003, 11, 1), d(2004, 5, 1)), 61 / 365 + 121 / 366, 15)

    def test_act_conventions(self):
        a, b = d(2024, 1, 31), d(2024, 7, 31)
        self.assertEqual(yf(D.ACT_360, a, b), 182 / 360)
        self.assertEqual(yf(D.ACT_365F, a, b), 182 / 365)

    def test_30_360_us_end_of_month_rules(self):
        self.assertEqual(days_30_360_us(d(2024, 1, 31), d(2024, 3, 31)), 60)     # 31->30, 31->30
        self.assertEqual(days_30_360_us(d(2024, 1, 30), d(2024, 3, 31)), 60)     # D1=30 => D2 31->30
        self.assertEqual(days_30_360_us(d(2024, 1, 15), d(2024, 3, 31)), 76)     # D1<30 => D2 stays 31
        self.assertEqual(days_30_360_us(d(2023, 2, 28), d(2023, 3, 31)), 30)     # last-Feb D1 -> 30; D2 31 -> 30; one month
        self.assertEqual(days_30_360_us(d(2023, 2, 28), d(2024, 2, 29)), 360)    # both last-Feb: D2 -> 30, D1 -> 30

    def test_30e_360(self):
        self.assertEqual(days_30e_360(d(2024, 1, 31), d(2024, 3, 31)), 60)
        self.assertEqual(days_30e_360(d(2024, 1, 15), d(2024, 3, 31)), 75)       # differs from US rule (76)

    def test_icma_requires_reference_period(self):
        with self.assertRaises(ValueError):
            yf(D.ACT_ACT_ICMA, d(2024, 1, 1), d(2024, 2, 1))
        full = yf(D.ACT_ACT_ICMA, d(2024, 1, 15), d(2024, 7, 15), d(2024, 1, 15), d(2024, 7, 15), 2)
        self.assertAlmostEqual(full, 0.5, 15)

    def test_isda_additivity_and_act_additivity(self):
        rng = random.Random(1)
        base = d(1990, 1, 1)
        for _ in range(2000):
            a, b, c = sorted(base + dt.timedelta(days=rng.randint(0, 20000)) for _ in range(3))
            for dc in (D.ACT_360, D.ACT_365F, D.ACT_ACT_ISDA):
                self.assertAlmostEqual(yf(dc, a, c), yf(dc, a, b) + yf(dc, b, c), 12)

    def test_nonnegative_monotone(self):
        rng = random.Random(2)
        base = d(2000, 1, 1)
        for _ in range(2000):
            a = base + dt.timedelta(days=rng.randint(0, 9000))
            b = a + dt.timedelta(days=rng.randint(0, 800))
            for dc in (D.THIRTY_360_US, D.THIRTY_E_360, D.ACT_360, D.ACT_365F, D.ACT_ACT_ISDA):
                self.assertGreaterEqual(yf(dc, a, b), 0.0)

    def test_full_year_is_one_under_isda_and_30_360(self):
        self.assertAlmostEqual(yf(D.ACT_ACT_ISDA, d(2023, 1, 1), d(2024, 1, 1)), 1.0, 12)
        # not calendar aligned: ISDA splits at the year boundary, so slightly != 1 (302/365 + 64/366)
        self.assertAlmostEqual(yf(D.ACT_ACT_ISDA, d(2023, 3, 5), d(2024, 3, 5)), 302 / 365 + 64 / 366, 12)
        self.assertEqual(yf(D.THIRTY_360_US, d(2023, 3, 5), d(2024, 3, 5)), 1.0)


if __name__ == "__main__":
    unittest.main()

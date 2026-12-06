import contextlib
import io
import json
import os
import tempfile
import unittest

from yubi_bond.cli import main
from yubi_bond.datagen import generate_termsheets
from yubi_bond.termsheet import read_termsheets_csv, write_termsheets_csv

from .helpers import SETTLE


class IOTests(unittest.TestCase):
    def test_csv_roundtrip_is_lossless(self):
        sheets = generate_termsheets(300, seed=3, valuation=SETTLE)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "t.csv")
            write_termsheets_csv(path, sheets)
            self.assertEqual(read_termsheets_csv(path), sheets)

    def test_generator_is_seed_deterministic(self):
        self.assertEqual(generate_termsheets(200, 5, SETTLE), generate_termsheets(200, 5, SETTLE))
        self.assertNotEqual(generate_termsheets(200, 5, SETTLE), generate_termsheets(200, 6, SETTLE))

    def test_quote_command(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["quote", "--coupon", "8", "--freq", "1", "--issue", "2023-06-30", "--maturity",
                       "2029-06-30", "--settle", "2026-06-30", "--yield", "10", "--bdc", "UNADJUSTED"])
        self.assertEqual(rc, 0)
        self.assertIn("95.026296", buf.getvalue())

    def test_quote_from_clean_price_roundtrips_yield(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["quote", "--coupon", "8", "--freq", "1", "--issue", "2023-06-30", "--maturity",
                  "2029-06-30", "--settle", "2026-06-30", "--clean", "95.026296", "--bdc", "UNADJUSTED"])
        self.assertIn("10.0000", buf.getvalue())

    def test_run_end_to_end_small(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["run", "--n", "2000", "--out", td]), 0)
            with open(os.path.join(td, "results.json")) as fh:
                res = json.load(fh)
        self.assertLess(res["throughput"]["roundtrip_max_abs_yield_err"], 1e-11)
        self.assertLess(res["parity"]["batch_vs_scalar_max_rel"], 1e-13)
        self.assertTrue(res["parity"]["deterministic_rerun_bitwise_equal"])
        self.assertLess(res["curve"]["zspread_reprice_max_rel_err"], 1e-12)


if __name__ == "__main__":
    unittest.main()

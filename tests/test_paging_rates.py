"""The paging alternative rate must stay a probability above the clean rate."""
import unittest

from fcontracts.contracts import wilson_upper
from fcontracts.paging import p1_for, page_times_one


class PagingRates(unittest.TestCase):
    def test_small_rates_are_unchanged(self):
        for p0, expected in ((1e-6, 0.005), (0.001, 0.01), (0.05, 0.5)):
            self.assertAlmostEqual(float(p1_for(p0)), expected)

    def test_large_rates_stay_between_p0_and_one(self):
        for p0 in (0.1, wilson_upper(0, 20), 0.5, 0.99):
            self.assertTrue(p0 < float(p1_for(p0)) < 1.0, p0)

    def test_both_tests_page_on_a_solid_run_after_a_small_calibration(self):
        p0 = wilson_upper(0, 20)
        for kind in ("sr", "cusum"):
            with self.subTest(kind=kind):
                pages = page_times_one(range(100, 200), p0, float(p1_for(p0)), 1e7, kind)
                self.assertTrue(pages)


if __name__ == "__main__":
    unittest.main()

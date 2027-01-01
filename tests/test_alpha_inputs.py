import unittest

import numpy as np

from fcontracts.contracts import FeatureContract


class AlphaInputs(unittest.TestCase):
    def test_alpha_outside_zero_to_one_is_rejected(self):
        for bad in (-0.1, 0, 1, 5, float("nan"), float("inf"), True, "0.01", None):
            with self.subTest(alpha=bad), self.assertRaisesRegex(ValueError, "alpha"):
                FeatureContract([], bad)

    def test_ordinary_and_numpy_values_are_accepted(self):
        for good in (1e-4, 0.01, 0.5, np.float32(0.05)):
            self.assertEqual(FeatureContract([], good).alpha, good)


if __name__ == "__main__":
    unittest.main()

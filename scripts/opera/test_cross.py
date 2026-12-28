import unittest
import numpy as np
from sklearn.metrics import roc_auc_score
from cross_mechanism import breakdown
from cross_probe import fit


class TestCross(unittest.TestCase):
    def test_decomposition_and_ties(self):
        records = {
            "u": [(0, 0, 0.5), (1, 1, 0.5), (2, 1, 0.9)],
            "v": [(0, 1, 0.2), (1, 0, 0.3), (2, 0, 0.4)],
        }
        b = breakdown(records, np.array([0, 1, 6]))
        self.assertEqual(b["pairs"], 9)
        self.assertEqual(b["item"]["pairs"], 3)
        self.assertEqual(b["student"]["pairs"], 4)
        self.assertAlmostEqual(b["student"]["same"], 0.375)
        self.assertAlmostEqual(b["item"]["same"], 2 / 3)
        self.assertAlmostEqual(
            b["auc"], roc_auc_score([0, 1, 1, 1, 0, 0], [0.5, 0.5, 0.9, 0.2, 0.3, 0.4])
        )
        self.assertEqual(b["zero"]["n"], 2)

    def test_static_fit(self):
        from sklearn.linear_model import Ridge

        x = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
        z = fit(x, np.array([2, 1, 0]), np.array([1, 1, 0]))
        ref = Ridge(alpha=1).fit(x[[0, 0, 1]], [0, 1, 1]).predict(x)
        np.testing.assert_allclose(z, ref)


if __name__ == "__main__":
    unittest.main()

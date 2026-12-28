import unittest
import numpy as np
from mech_bayes import predict


class TestCausality(unittest.TestCase):
    def test_future_unseen(self):
        z = np.array([1.0, -2.0, 0.1, 0.3, -1.0])
        y = np.array([0, 1, 0, 1, 1])
        for k in ("static", "flat", "rasch", "decay"):
            changed = z.copy()
            changed[3:] += 20
            r = y.copy()
            r[2:] = 1 - y[2:]
            a = predict(z, y, 0.8, k)
            b = predict(changed, r, 0.8, k)
            np.testing.assert_allclose(a[:2], b[:2], atol=1e-12)
            self.assertTrue(np.logical_and(a > 0, a < 1).all())

    def test_difficulty_adjustment(self):
        y = np.array([1, 1])
        for k in ("static", "flat"):
            self.assertAlmostEqual(
                predict(np.array([2.0, 0.0]), y, 0.8, k)[0],
                predict(np.array([-2.0, 0.0]), y, 0.8, k)[0],
            )
        for k in ("rasch", "decay"):
            self.assertGreater(
                predict(np.array([-2.0, 0.0]), y, 0.8, k)[0],
                predict(np.array([2.0, 0.0]), y, 0.8, k)[0],
            )

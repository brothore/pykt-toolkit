import unittest
import numpy as np
from semantic_geo import variants, unit


class StaticTransforms(unittest.TestCase):
    def test_shared_ids_and_negative_control(self):
        rng = np.random.default_rng(42)
        q, f = rng.normal(size=(2, 80, 32)).astype(np.float32)
        f[:4] = 0
        a = dict(variants("direct", q, f))
        np.testing.assert_allclose(a["center"].mean(0), 0, atol=1e-6)
        np.testing.assert_allclose(a["orth"] @ unit(q.mean(0)), 0, atol=1e-6)
        for key in ("mix", "sham"):
            np.testing.assert_array_equal(a[key][:4], unit(q)[:4])
        x, y = [(a[key]-unit(q))[4:] for key in ("mix", "sham")]
        self.assertTrue((np.linalg.norm(x-y, axis=1)>0.1).all())
        np.testing.assert_allclose(np.sort(x, axis=0), np.sort(y, axis=0), atol=1e-6)
        z = unit(f[4:]-f[4:].mean(0))
        np.testing.assert_allclose(4*x@x.T, z@z.T, atol=1e-6)
        self.assertEqual(set(dict(variants("flash", f, f))), {"center","orth"})

if __name__ == "__main__":
    unittest.main()

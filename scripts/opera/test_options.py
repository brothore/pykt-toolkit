"""Synthetic tests for leakage and linkage constraints."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from explain import save
from model import Questions
from option_tables import blend, knn
from option_vectors import FILE
from prepare import digest
from qoption_vectors import raw_options


class TestOptions(unittest.TestCase):
    def test_role_control(self):
        x = np.eye(4, dtype=np.float32)
        expected = np.array([0.5, 0.125, 0.25, 0.125])
        np.testing.assert_allclose(blend(x[0], x[1:], 1), expected)
        np.testing.assert_allclose(blend(x[0], x[1:3], 0), blend(x[0], x[1:3], 1))
        q = dict(stem="计算", options={"A": "2", "B": "3"}, kcs=["加法"], answer="A")
        self.assertEqual(
            raw_options(q),
            raw_options(dict(q, answer="B", uid=1, choice="B", response=0)),
        )

    def test_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "data").mkdir()
            save(d / "map.json", {str(i): i for i in range(7)})
            save(d / "items.json", [dict(id=i, invalid=i == 6) for i in range(7)])
            save(d / "data/no_q.json", [6])
            x = np.random.default_rng(0).normal(size=(7, 1024)).astype("float32")
            x[6] = 0
            np.save(d / FILE, x)
            g = np.full((7, 4), -1, dtype=np.int64)
            g[:6] = knn(x[:6])

            def store(a):
                np.save(d / "neighbors.npy", a)
                save(
                    d / "manifest.json",
                    dict(
                        mode="full",
                        map_hash=digest(d / "map.json"),
                        items_hash=digest(d / "items.json"),
                        sha256=digest(d / FILE),
                        qa="test",
                        graph=digest(d / "neighbors.npy"),
                    ),
                )

            store(g)
            t = Questions(d, d, "full", 8)
            q = torch.tensor([1])
            self.assertTrue(torch.equal(t.representation(q), t.semantic(q)))
            with torch.no_grad():
                t.semantic.weight[g[1, 0]] += 1
            torch.testing.assert_close(t.representation(q), t.semantic(q) + 0.125)
            t(torch.tensor([6])).sum().backward()
            self.assertEqual(float(t.semantic.weight.grad.abs().sum()), 0)
            for v in (1, 6, g[1, 1], -1):
                bad = g.copy()
                bad[1, 0] = v
                store(bad)
                with self.assertRaises(ValueError):
                    Questions(d, d, "full", 8)


if __name__ == "__main__":
    unittest.main()

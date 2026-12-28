"""Synthetic prefix invariance, student isolation, ensemble alignment."""
import unittest
import numpy as np
from semantic_oof import prior
from semantic_context import features as contextual
from semantic_scale import causal
from semantic_bag import blend
from oof_features import features
import torch


class CausalFeatures(unittest.TestCase):
    def test_no_current_answer_or_future(self):
        g=np.random.default_rng(427)
        scores=g.uniform(.01,.99,(10,6))
        profile=g.normal(size=(10,8))
        tables=[g.normal(size=(10,16))*.1 for _ in range(2)]
        kc=[{j%3} for j in range(10)]
        meta=(g.normal(size=(10,8)),kc)
        q=g.integers(0,10,size=26)
        y=g.integers(0,2,size=26)
        def block(ids,labels):
            x,cuts=features(ids,labels,scores,tables,meta)
            self.assertEqual(cuts,[15,35,55,67])
            return np.column_stack([x,causal(ids,labels,scores),
                                   *contextual(ids,labels,profile,scores,kc)])
        full=block(q,y)
        for k in range(len(q)):
            alt=y[:k+1].copy()
            alt[-1]=1-alt[-1]
            np.testing.assert_allclose(full[k],block(q[:k+1],alt)[-1],atol=1e-8)

    def test_prior_excludes_masked_target(self):
        tables=[np.eye(4),np.eye(4)]
        t=torch.tensor([[0,1,2,3],[0,1,1,0],[1,1,0,1]])
        x=prior([('train',t,4)],tables)
        t[1,2]=0
        t[1,0]=1
        np.testing.assert_array_equal(x,prior([('train',t,4)],tables))
        np.testing.assert_allclose(x[:,0],np.log1p([0,1,0,1]))

    def test_alignment(self):
        x={'a':[(2,0,.8)]}
        y={'a':[(2,0,.2)]}
        self.assertAlmostEqual(blend([x,y],[.25,.75])['a'][0][2],.35)
        for bad in [{'b':[(2,0,.2)]},{'a':[(3,0,.2)]},{'a':[(2,1,.2)]}]:
            with self.assertRaises(AssertionError):
                blend([x,bad],[.5,.5])


if __name__=='__main__':
    unittest.main()

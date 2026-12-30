"""Static transformation checks with no training inputs."""
import unittest
import numpy as np
from kt_material import render,unit

class TestBridge(unittest.TestCase):
    def test_no_label(self):
        x=dict(primary='单位换算',action='米化为厘米')
        a=render('forward',x,{'answer':'A'})
        b=render('forward',x,dict(answer='C',response=1,uid=10))
        self.assertEqual(a,b)
        self.assertNotIn('C',a)
    def test_filter(self):
        q=dict(answer='B')
        self.assertEqual(render('solve',dict(choice='B',steps=['3+2=4']),q),'')
        self.assertEqual(render('solve',dict(choice='A',steps=['3+2=5']),q),'')
        self.assertEqual(render('solve',dict(choice='B',steps=['3+2=5']),q),'3+2=5')
        x=dict(nodes=[dict(action='乘积',parents=[1],tag='直接运算')])
        self.assertEqual(render('edges',x,q),'')
    def test_scale(self):
        a=np.array([[3,4],[7,24]],dtype=np.float32)
        np.testing.assert_allclose(np.linalg.norm(unit(a),axis=1),1.)
        with self.assertRaises(AssertionError):unit(np.zeros((1,2)))

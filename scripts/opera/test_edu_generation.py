import unittest
from edu_generation import cases,request
from jsonschema import Draft202012Validator

class TestGeneration(unittest.TestCase):
    def test_disjoint(self):
        a,b=({q['id'] for q in cases(k)} for k in ['dev','hold'])
        self.assertEqual((len(a),len(b),len(a&b)),(18,32,0))

    def test_inputs(self):
        for v in ['A','B','C']:
            for q in cases('dev')+cases('hold'):
                other=dict(q,uid=52,response=1,choice='C',fold=1,difficulty=0.9)
                if v!='A': other.update(answer='missing',kcs=['hidden'])
                self.assertEqual(request(q,v),request(other,v))
                Draft202012Validator.check_schema(request(q,v)['response_format']['schema'])

class TestMath(unittest.TestCase):
    def test_exact(self):
        from edu_math import incorrect
        self.assertEqual(incorrect('108 + 297 = 402'),['108+297=402'])
        self.assertFalse(incorrect('5 + 12 × 10 = 125'))
        self.assertFalse(incorrect('0÷136=0'))
        self.assertTrue(incorrect('3×4+6+8=24'))
        self.assertFalse(incorrect('估算 8÷3≈2.67'))

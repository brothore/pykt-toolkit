import unittest
from edu_split import groups,build
from edu_split_audit import expression,map_error,cue_ok,exercise_ok

class TestSplit(unittest.TestCase):
    def test_disjoint(self):
        u=groups();self.assertEqual([len(t) for t in u.values()],[32,16,2])
        self.assertEqual(len({q['id'] for g in u.values() for q in g}),50)

    def test_isolation(self):
        for q in groups()['fresh']:
            for task in ['B','solve','skill','exercise','error','verify']:
                changed=dict(q,answer='SECRET',kcs=['PRIVATE'],response=1,uid='PERSON')
                if task in ('verify','error'):changed['options']={'A':'HIDDEN'}
                self.assertEqual(build(q,task),build(changed,task))

    def test_open_ended(self):
        self.assertIn('3+2',build(dict(stem='3+2'),'verify')['messages'][0]['content'])
    def test_mapping(self):
        q=dict(stem='33只与25只重叠10只',options=dict(A='38',B='48',C='$$58$$'),answer='B')
        x={'reason':'忽略重叠','expression':'33+25'}
        self.assertEqual(map_error(q,x),'mapped_C')
        self.assertEqual(map_error(q,dict(x,expression='33+25-10')),'correct_option')
        self.assertEqual(map_error(q,dict(x,expression='33+26')),'unverified')
        self.assertEqual(map_error(dict(q,options=dict(A='58',C='58')),x),'no_unique_match')
        self.assertEqual(expression('4×(8-3)','4 8 3'),20)
        for s in ['2**3','f(2)','2/0','2+2']:
            with self.assertRaises((ValueError,ZeroDivisionError)):expression(s,'2 3 0')
    def test_gates(self):
        q=dict(stem='$$5$$加2',options={'A':'7'})
        self.assertTrue(cue_ok(q,dict(cue='5加',action='相加')))
        x=dict(question='3加2',keep='加法',remove='大数',answer='5')
        self.assertEqual(exercise_ok(q,x,dict(answer='5',check='3+2=6')),'bad_check')
        self.assertEqual(exercise_ok(q,x,dict(answer='5',check='3+2=5')),'agree')

class TestTaxonomy(unittest.TestCase):
    def test_order(self):
        from edu_taxonomy import build as tax
        for q in groups()['fresh']:
            req=tax(q,'forward')
            self.assertEqual(req,tax(dict(q,answer='SECRET',kcs=['PRIVATE'],uid=3),'forward'))
            def labels(r):
                return r['response_format']['schema']['properties']['primary']['enum']
            self.assertEqual(labels(req),list(reversed(labels(tax(q,'reverse')))))

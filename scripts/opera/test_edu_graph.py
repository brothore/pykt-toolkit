from edu_graph_audit import *
import unittest

class GraphTest(unittest.TestCase):
    def test_inputs(self):
        qs,ps=samples()
        self.assertEqual(len({q['id'] for q in qs+ps}),36)
        for q in qs:
            for t in ['single','edges','shape']:
                self.assertEqual(build(q,t),build(dict(q,answer='X',kcs=['X'],response=0,uid=45),t))

    def test_matching(self):
        self.assertEqual(matches(['A','B'],[['A','B'],['A']]),2)
        self.assertEqual(matches(['A'],[['A'],['A']]),1)
        self.assertEqual(matches(['B','C'],[['A']]),0)

    def test_dag(self):
        def dag(*parents):return dict(nodes=[dict(action='计算',parents=p) for p in parents])
        for shape,p in PARENTS.items():
            self.assertEqual(classify(dag(*p),'edges'),shape)
            self.assertEqual(classify(dict(dag(*p),shape=shape),'shape'),shape)
        for p in [([1],),([],[2]),([],[0]),([],[1,1])]:
            self.assertEqual(classify(dag(*p),'edges'),'invalid')
        self.assertEqual(classify(dict(dag([],[]),shape='单步'),'shape'),'invalid')

class PlanTest(unittest.TestCase):
    def test_alignment(self):
        import edu_plan as p
        from edu_plan_audit import parse
        for q in p.new():
            for t in ('hard','plan'):
                self.assertEqual(p.build(q,t),p.build(dict(q,answer='X',kcs=['X'],uid=9,response=0),t))
        row=dict(actions=['乘积','求和'],shape='单步',primary='直接运算',secondary='无')
        self.assertEqual(parse(row,'plan')[:2],('invalid',['直接运算']))
        self.assertEqual(parse(dict(row,shape='两步串行'),'plan')[0],'两步串行')
    def test_probe_disjoint(self):
        from edu_plan import new
        a,b=samples()
        self.assertEqual(len({q['id'] for q in a+b+new()}),48)

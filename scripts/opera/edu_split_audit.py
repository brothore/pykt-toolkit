"""Audit the raw independent generations, without modifying any of them."""
import ast,csv,operator
from collections import Counter
from fractions import Fraction
from edu_split import ROOT,C,groups,read,save,sha,json,build,norm,re,eligible,validate
from edu_math import incorrect

def expression(text,stem):
    s=norm(text).replace('×','*').replace('÷','/').replace('−','-')
    if not re.fullmatch(r'[0-9()+*/-]{3,80}',s):raise ValueError('syntax')
    if Counter(re.findall(r'\d+',s))-Counter(re.findall(r'\d+',stem)):raise ValueError('unanchored')
    ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value)==int:return Fraction(n.value)
        if isinstance(n,ast.BinOp) and type(n.op) in ops:return ops[type(n.op)](visit(n.left),visit(n.right))
        raise ValueError('unsupported')
    tree=ast.parse(s,mode='eval').body
    if not isinstance(tree,ast.BinOp):raise ValueError('no_operation')
    return visit(tree)

def map_error(q,x):
    if not x.get('expression','').strip() or not x.get('reason','').strip():return 'empty'
    try:value=expression(x['expression'],q['stem'])
    except (SyntaxError,ValueError,ZeroDivisionError):return 'unverified'
    keys=[k for k,s in q['options'].items() if re.fullmatch('[0-9]+',norm(s)) and int(norm(s))==value]
    if len(keys)!=1:return 'no_unique_match'
    if keys[0]==q['answer']:return 'correct_option'
    return 'mapped_'+keys[0]

def cue_ok(q,x):
    cue=norm(x.get('cue',''))
    return bool(cue and x.get('action','').strip() and any(cue in norm(t) for t in [q['stem'],*q['options'].values()]))

def exercise_ok(q,x,z):
    if not x.get('question','').strip() or not x.get('keep','').strip() or not x.get('remove','').strip():return 'missing'
    if norm(q['stem'])==norm(x['question']):return 'copy'
    if not z.get('check','').strip() or incorrect(z['check']):return 'bad_check'
    if norm(z.get('answer','')) in ('','?','无解','多解','不确定'):return 'unknown'
    return 'agree' if norm(z['answer'])==norm(x['answer']) else 'different'

def collect(q,t):
    p=ROOT/t/str(q['id'])
    m=read(p/'identity.json')
    assert sha(p/m['file'])==m['sha']
    raw=read(p/m['file'])
    req=build(q,t)
    assert req==read(p/'request.json')
    rec=read(p/'record.json')
    assert rec['usage']==raw['usage'] and rec['id']==q['id']
    if 'output' in rec:
        assert raw['choices'][0]['finish_reason']=='stop'
        assert json.loads(raw['choices'][0]['message']['content'])==rec['output']
        validate(rec['output'],req['response_format']['schema'])
    return rec.get('output',{})

def run():
    rows=[]; cards=[]
    old={r['id']:r.get('output',{}) for r in read(C/'B-hold/rows.json')}
    for split,qs in groups().items():
        for q in qs:
            i=q['id']
            a=collect(q,'solve')
            if split=='probe':
                assert q['answer']=='?'
                print('probe',i,a)
                continue
            b=old[i] if split=='old' else collect(q,'B')
            s=collect(q,'skill')
            x=collect(q,'exercise')
            e=collect(q,'error') if eligible(q) else {}
            z=collect(dict(id=i,stem=x['question']),'verify') if x.get('question','').strip() else {}
            flag=map_error(q,e) if eligible(q) else 'ineligible'
            check=exercise_ok(q,x,z)
            wrong=any(incorrect(step) for step in a.get('steps',[]))
            ok=a.get('choice')==q['answer']
            rows.append(dict(split=split,id=i,answer=q['answer'],B=b.get('choice',''),D=a.get('choice',''),
                     B_ok=int(b.get('choice')==q['answer']),D_ok=int(ok),equation_flag=int(wrong),
                     old_level=b.get('level',''),tag=s.get('primary',''),cue=int(cue_ok(q,s)),error=flag,exercise=check))
            card=dict(id=i,split=split,status='candidate_only',steps=None,operation=None,error=None,exercise=None)
            if ok and not wrong and a.get('steps') and all(t.strip() for t in a['steps']):
                card['steps']=a['steps']
                if cue_ok(q,s):card['operation']=s
                if flag.startswith('mapped_'):card['error']=dict(**e,option=flag.split('_')[1])
                if check=='agree':card['exercise']=dict(**x,verification=z)
            cards.append(card)
    save(ROOT/'candidates.json',cards)
    with (ROOT/'audit.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for split in ['old','fresh','all']:
        r=[t for t in rows if split in (t['split'],'all')]
        print(split,Counter((t['B_ok'],t['D_ok']) for t in r))
        for key in ['cue','error','exercise','tag','equation_flag']:print(key,Counter(t[key] for t in r))
    print('screened',[(k,sum(bool(t[k]) for t in cards)) for k in ('steps','operation','error','exercise')])
if __name__=='__main__':run()

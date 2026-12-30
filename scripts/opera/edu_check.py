"""Recheck immutable C19 responses. Only screened candidates, never a training input."""
import csv, re, unicodedata
from collections import Counter
from edu_generation import C, cases, read, request, sha, save,validate

def norm(s):
    for a,b in [(r'\times','×'),(r'\div','÷'),(r'\;',''),(r'\,','')]:s=s.replace(a,b)
    return re.sub(r'[\s$]','',unicodedata.normalize('NFKC',s))

def screen(q,row):
    v=row['version']
    x=row.get('output',{})
    problems=set(row['issues'])
    if not x or v=='A':return sorted(problems)
    if x['choice']=='?':
        if x['level']!='不足':problems.add('level_when_abstaining')
        return sorted(problems)
    if x['level']=='不足':problems.add('level')
    from edu_math import incorrect
    if any(incorrect(step) for step in x["steps"]):problems.add("equation")
    if any(not a.strip() for a in x['steps']):problems.add('empty_step')
    if norm(x['easier'])==norm(q['stem']):problems.add('copy')
    d=x['distractor']
    if d!='?' and x['mistake'].strip() in ('','?','无'):problems.add('empty_error')
    if v=='C':
        if x['status']!='充分' or not x['skill'].strip():problems.add('skill')
        if not norm(x['cue']) or norm(x['cue']) not in norm(q['stem']):problems.add('cue')
        if x['removed'].strip() in ('','无','?'):problems.add('removed')
        if d=='?':
            if x['wrong'] or x['mistake']:problems.add('unmapped')
        else:
            answer=norm(q['options'][d])
            if norm(x['wrong'])!=answer:problems.add('option_text')
            if re.fullmatch(r'\d+',answer):
                nums=re.findall(r'\d+(?:\.\d+)?',norm(x['mistake']))
                if not nums or nums[-1]!=answer:problems.add('last_number')
    return sorted(problems)

def assess(v,split):
    d=C/(v+'-'+split)
    data=cases(split);rows=read(d/'rows.json')
    assert len(data)==len(rows)
    checks=[]
    for q,r in zip(data,rows):
        assert q['id']==r['id']
        p=d/str(q['id'])
        body=read(p/'request.json')
        assert body==request(q,v)
        meta=read(p/'response.json')
        assert meta['sha']==sha(p/meta['raw'])
        if 'output' in r:
            validate(r['output'],body['response_format']['schema'])
            import json
            assert json.loads(read(p/meta['raw'])['choices'][0]['message']['content'])==r['output']
        x=r.get('output',{})
        checks.append(dict(version=v,split=split,id=q['id'],schema=int(bool(x)),choice=x.get('choice',''),answer=q['answer'],
                  match=int(x.get('choice')==q['answer']),abstain=int(x.get('choice')=='?'),
                  distractor=x.get('distractor',''),tokens=r['usage']['completion_tokens'],flags=' '.join(screen(q,r))))
    return checks

def report():
    checks=[];totals=[]
    for v,split in [('A','dev'),('B','dev'),('C','dev'),('B','hold'),('C','hold')]:
        z=assess(v,split)
        checks.extend(z)
        real=[r for r in z if r['id']>=0]
        votes=[r for r in real if r['choice'] not in ('?','')]
        dist=[r for r in real if r['distractor'] not in ('?','')]
        totals.append(dict(version=v,split=split,n=len(real),schema=sum(r['schema'] for r in real),
            matched=sum(r['match'] for r in real),incorrect=sum(1-r['match'] for r in votes),
            abstain=sum(r['abstain'] for r in real),dist=len(dist),
            invalid_dist=sum(r['distractor'] in (r['choice'],r['answer']) for r in dist),
            probes_abstained=sum(r['abstain'] for r in z if r['id']<0) if split=='dev' else '',
            tokens=sum(r['tokens'] for r in z)))
    for name,items in [('checks',checks),('totals',totals)]:
        with (C/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    for row in totals:print(row)
if __name__=='__main__':report()

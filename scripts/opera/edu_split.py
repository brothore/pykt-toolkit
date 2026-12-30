"""C20. Separate stateless jobs, content-addressed request/response pairs."""
from edu_generation import (R,C,ITEMS,WEIGHTS,URL,Path,read,save,sha,cases,obj,enum,S,request,
                             validate,requests,subprocess,time,json,random,sys,cf,signal)
from edu_check import norm
import re

ROOT=R/'edu_split'
TAGS='事实提取 概念辨析 方向转换 单位换算 位值进退位 运算顺序 数量关系建模 多步运算 估算比较 边界取整 重叠去重 分类枚举 空间表征 周期日期 逆向检验 直接运算 其他'.split()

def groups():
    old=cases('hold')
    prior=cases('dev')
    exclude={q['id'] for q in old+prior}
    fresh=random.Random(2020).sample([q for q in read(ITEMS) if q['id'] not in exclude],16)
    return dict(old=old,fresh=fresh,probe=prior[-2:])

def build(q,task):
    if task=='B':return request(q,'B')
    inp=dict(题干=q['stem']) if task in ('verify','error') else dict(题干=q['stem'],选项=q['options'])
    if task=='solve':
        text='独立解三年级数学选择题。只输出最短的解题依据，先算后选，检查运算优先级、端点计数及题目是选对还是选错。每步一条短式或短句，等式用普通数字及+-×÷，不写LaTeX。仅在缺图、缺条件或没有唯一解时选 ?。'
        schema=obj(steps=dict(type='array',items=S,minItems=1,maxItems=5),choice=enum([*q['options'],'?']))
    elif task=='skill':
        text='作为数学教师指出区分本题与普通口算的首要认知操作 primary，给出题干或一个选项中的连续原文片段 cue，要求逐字摘录。action 用一句短语说明必须完成的具体操作，load 用短语指出需额外保持的信息，没有则写无。不作答，不输出选项字母或正确结果。'
        schema=obj(primary=enum(TAGS),cue=S,action=S,load=S)
    elif task=='error':
        text='假设小学生只犯一个可解释的概念错误。仅根据题干写出由这个误区导致的算式，以及错因。算式必须只用原题中数字和+-×÷，不得写等号或结果，不允许用算错来凑数。没有自然路径时两个字段均留空。'
        inp=dict(题干=q['stem'])
        schema=obj(reason=S,expression=S)
    elif task=='exercise':
        text='编一道同核心操作的三年级简化题。仅通过减小数值、减少信息或提供一个中间量降低负担，保留关键操作。短题独立完整，唯一解，无选择项，不引用原题，不使用图。answer 只填数值或最短概念，不带单位或说明。无法简化则均为空串。'
        schema=obj(keep=S,remove=S,question=S,answer=S)
    elif task=='verify':
        inp=dict(题目=q['stem'])
        text='独立求解一道小学题，写一条验算式或依据。answer 只填数值或最短概念，不带单位和说明。条件不足或多解写 ?。'
        schema=obj(check=S,answer=S)
    else:raise KeyError(task)
    body=request(q,'B') if task!='verify' else request(dict(stem='',options={'A':''}),'B')
    body['messages'][0]['content']=text+'\n'+json.dumps(inp,ensure_ascii=False)
    body['response_format']['schema']=schema
    body['max_tokens']=300
    return body

def send(job):
    q,t=job
    p=ROOT/t/str(q['id'])
    p.mkdir(exist_ok=True,parents=True)
    req=build(q,t)
    if (p/'request.json').exists():assert read(p/'request.json')==req
    else: save(p/'request.json',req)
    meta=p/'identity.json'
    if not meta.exists():
        response=requests.post(URL+'/v1/chat/completions',json=req,timeout=180)
        f=p/f'{time.time_ns()}.raw'
        f.write_bytes(response.content)
        response.raise_for_status()
        save(meta,dict(file=f.name,sha=sha(f)))
    f=p/read(meta)['file']
    assert sha(f)==read(meta)['sha']
    data=read(f);ans=data['choices'][0]
    rec=dict(task=t,id=q['id'],usage=data['usage'],finish=ans['finish_reason'])
    try:
        output=json.loads(ans['message']['content'])
        validate(output,req['response_format']['schema'])
        if ans['finish_reason']!='stop': raise ValueError('truncated')
        rec['output']=output
    except Exception as e:rec['error']=str(e)[:150]
    save(p/'record.json',rec)
    print(t,q['id'],rec['finish'],flush=True)
    return rec

def eligible(q):
    return sum(bool(re.fullmatch('[0-9]+',norm(x))) for x in q['options'].values())>=2

def main(stage):
    d=ROOT/(stage+'_v2');d.mkdir(exist_ok=True,parents=True)
    sets=groups(); real=sets['old']+sets['fresh']
    spec=read(C/'B-hold/spec.json')
    assert sha(WEIGHTS)==spec['weights'] and sha(ITEMS)==spec['items']
    conf=dict(weights=spec['weights'],items=spec['items'],source=sha(Path(__file__)),base=sha(Path('edu_generation.py')),plan=sha(Path('edu_split.md')),groups={k:[q['id'] for q in v] for k,v in sets.items()})
    if (d/'spec.json').exists():assert read(d/'spec.json')==conf
    else:save(d/'spec.json',conf)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(75))
    with (d/'server.log').open('a') as log:
        proc=subprocess.Popen(spec['cmd'],stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if proc.poll() is not None:raise RuntimeError('server failed')
                try:
                    if requests.get(URL+'/health',timeout=2).ok:break
                except requests.RequestException:pass
                time.sleep(1)
            else:raise TimeoutError('startup')
            with cf.ThreadPoolExecutor(8) as pool:
                if stage=='core':
                    jobs=[(q,'solve') for q in real+sets['probe']]+[(q,'skill') for q in real]+[(q,'B') for q in sets['fresh']]
                    rows=list(pool.map(send,jobs))
                elif stage=='extra':
                    rows=list(pool.map(send,[(q,'exercise') for q in real]+[(q,'error') for q in real if eligible(q)]))
                    jobs=[(dict(id=r['id'],stem=r['output']['question']),'verify') for r in rows if r['task']=='exercise' and r.get('output',{}).get('question','').strip()]
                    rows+=list(pool.map(send,jobs))
                else:raise ValueError(stage)
            save(d/'rows.json',rows)
        finally:
            proc.terminate()
            try:proc.wait(15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':main(sys.argv[1])

"""C19 static-only educational annotation. No student records or KT imports."""
import concurrent.futures as cf
import hashlib, json, os, random, signal, subprocess, sys, time
from pathlib import Path
import requests
from jsonschema import validate
from explain import save

R=Path('/data/opera-review')
C=R/'edu_generation'
ITEMS=R/'v4/items/3/items.json'
WEIGHTS=R/'models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf'
IDS=[0,1,100,500,1200,2000,2500,3111,4000,4800,5500,6400,7000,7500,8000,8922]
URL='http://127.0.0.1:18539'
def read(p): return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def cases(split):
    data=read(ITEMS)
    assert len(data)==9292 and all(q['id']==i for i,q in enumerate(data))
    if split=='hold':
        return random.Random(1919).sample([q for q in data if q['id'] not in IDS],32)
    assert split=='dev'
    probes=[dict(id=i,stem=s,options={'A':'2','B':'3','C':'4'},answer='?',kcs=[]) for i,s in [
        (-1,'根据下图，有几个三角形？（图片缺失）'),(-2,'小明原有若干本书，借出一本后还有几本？')]]
    return [data[i] for i in IDS]+probes

def obj(**props):
    return dict(type='object',properties=props,required=list(props),additionalProperties=False)
def enum(values):return dict(type='string',enum=list(values))
S=dict(type='string')
def request(q,version):
    keys=list(q['options'])
    inp={'题干':q['stem'],'选项':q['options']}
    if version=='A':
        inp.update(知识点=q['kcs'],参考答案=q['answer'])
        prompt='作为三年级数学教研员，提炼本题的认知要求、易错原因和一道降低难度的练习。给出答案字母，条件不足选 ?。各项简洁，不使用真实学生信息。'
        schema=obj(choice=enum(keys+['?']),demand=S,obstacle=S,easier=S)
    elif version=='B':
        prompt=('你是小学数学命题员。只根据题目独立解题，不能假设学生表现。按顺序写出最少必要操作 steps，每步要有可验算的结果。'
          '标出最高必要认知操作 level 和一道具体障碍 barrier。choice 写正确选项字母。挑一个错误选项 distractor，'
          '写一条可能产生该项的具体错误路径 mistake，不可牵强则填 ? 和空串。easier 是只去掉一个障碍、保留核心技能的简化练习，'
          'result 是其答案。缺图或缺条件无法判断时 choice 和 distractor 都填 ?，其他内容留空。用简短中文，不复述选项字母。')
        schema=obj(level=enum(['记忆','理解','执行','分析','不足']),steps=dict(type='array',items=S,maxItems=6),
                   choice=enum(keys+['?']),barrier=S,distractor=enum(keys+['?']),mistake=S,easier=S,result=S)
    else:
        from edu_revision import revise
        prompt,schema=revise(keys)
    return dict(model='opera',messages=[dict(role='user',content=prompt+'\n'+json.dumps(inp,ensure_ascii=False))],
        temperature=.1,top_p=1.,top_k=0,min_p=0,max_tokens=640,seed=42,
        response_format=dict(type='json_object',schema=schema),chat_template_kwargs=dict(enable_thinking=False))

def one(job):
    q,v,folder=job
    d=folder/str(q['id']);d.mkdir(exist_ok=True,parents=True)
    body=request(q,v)
    if (d/'request.json').exists():assert read(d/'request.json')==body
    else:save(d/'request.json',body)
    if not (d/'response.json').exists():
        start=time.monotonic()
        resp=requests.post(URL+'/v1/chat/completions',json=body,timeout=180)
        file=d/f'{time.time_ns()}.raw'
        file.write_bytes(resp.content)
        resp.raise_for_status()
        save(d/'response.json',dict(raw=file.name,sha=sha(file),seconds=time.monotonic()-start))
    ref=read(d/'response.json');file=d/ref['raw']
    assert ref['sha']==sha(file)
    raw=read(file);choice=raw['choices'][0]
    row=dict(id=q['id'],version=v,expected=q['answer'],usage=raw['usage'],finish=choice['finish_reason'],issues=[])
    try:
        x=json.loads(choice['message']['content'])
        validate(x,body['response_format']['schema'])
        assert row['finish']=='stop'
    except Exception as e:
        row['issues'].append('format')
        row['error']=str(e)[:250]
    else:
        row['output']=x
        if x['choice']!=q['answer']:row['issues'].append('choice')
        if v!='A':
            if x['distractor']!='?' and x['distractor'] in (x['choice'],q['answer']):row['issues'].append('distractor')
            if x['choice']=='?' and (x['distractor']!='?' or x['steps'] or x['easier'] or x['result']):row['issues'].append('abstention')
            if x['choice']!='?' and (not x['steps'] or not x['result'] or not x['easier'] or not x['barrier']):row['issues'].append('incomplete')
    save(d/'check.json',row)
    print(q['id'],row['issues'],flush=True)
    return row

def main(v,split):
    d=C/(v+'-'+split)
    d.mkdir(exist_ok=True,parents=True)
    jobs=[(q,v,d) for q in cases(split)]
    cmd=[str(R/'build/bin/llama-server'),'-m',str(WEIGHTS),'--host','127.0.0.1','--port','18539','--load-mode','none','-ngl','99','-c','32768','-np','8','-t','5','-tb','5','-b','1024','-ub','512','--cache-ram','0','--no-webui','--jinja','--chat-template-kwargs','{"enable_thinking":false}','--alias','opera','--reasoning-budget','0']
    meta=dict(cmd=cmd,weights=sha(WEIGHTS),items=sha(ITEMS),ids=[q['id'] for q,_,_ in jobs],code=sha(Path(__file__)),revision=sha(Path('edu_revision.py')) if v=='C' else None)
    if (d/'spec.json').exists():assert read(d/'spec.json')==meta
    else:save(d/'spec.json',meta)
    def stop(*_):raise SystemExit(75)
    signal.signal(signal.SIGTERM,stop)
    with (d/'server.log').open('a') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if proc.poll() is not None:raise RuntimeError('server stopped')
                try:
                    if requests.get(URL+'/health',timeout=2).ok:break
                except requests.RequestException:pass
                time.sleep(1)
            else:raise TimeoutError('startup')
            with cf.ThreadPoolExecutor(8) as pool:rows=list(pool.map(one,jobs))
            save(d/'rows.json',rows)
        finally:
            proc.terminate()
            try:proc.wait(10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':main(*sys.argv[1:])

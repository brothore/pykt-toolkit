"""C22 independent local calls. Only static question content enters the model."""
import edu_split as base
import edu_taxonomy as tax
from edu_split import (read,save,sha,Path,C,WEIGHTS,ITEMS,groups,json,obj,enum,S,
                       signal,sys,subprocess,cf,requests,URL,time,random,cases)
ROOT=base.R/'edu_graph'
PROBES={
 'single':['直接算出17+24。','计算36÷4。','求8乘7的积。'],
 'chain':['先算37-9，再将所得差乘3。','把16与8的和除以4。','6乘7的积比20大多少？'],
 'parallel':['分别计算36÷6和4×8，写出两个结果。','小青有9+3支笔，小林有15-4支笔，两人各有多少支？','分别求12和7的和以及12和7的差。'],
 'merge':['计算(15+6)×(18-9)，括号内分别先算。','求12×3和8×4两个积的和。','甲每盒6支买4盒，乙每盒5支买3盒。先分别算两人支数，再相加。']}
SHAPES=['单步','两步串行','两步独立','三步串行','两步独立后汇合','一步产出供两步使用','其他']
def samples():
    exclude={q['id'] for g in [cases('dev'),*groups().values()] for q in g}
    qs=random.Random(2222).sample([q for q in read(ITEMS) if q['id'] not in exclude],24)
    assert set(read(Path('edu_graph_ref.json')))=={str(q['id']) for q in qs}
    return qs,[dict(id=-101-i,stem=t,options={}) for i,t in enumerate(sum(PROBES.values(),[]))]

def build(q,task):
    body=tax.build(q,'forward')
    if task=='single':return body
    common=('小学数学教研。只给出完成题目所需的最短认知操作，不给答案。每一步写一个短动宾短语，不要把读题、输出、选择选项算作步骤。'
      '直接计算只需一步，每个独立的算式各算一步。按结果依赖排序，互不依赖时按题面出现顺序。提取一段关键原文 cue。最多三个核心步骤。')
    if task=='edges':
        prompt=common+'每步写 action 和标签 tag，parents 只填写本步直接用到的先前步骤序号，从1开始。没有依赖填空数组 []，两个独立结果均被用到时填 [1,2]。'
        node=obj(action=S,tag=enum(tax.LABELS),parents=dict(type='array',items=dict(type='integer',minimum=1,maximum=2),maxItems=2))
        schema=obj(cue=S,nodes=dict(type='array',items=node,minItems=1,maxItems=3))
    elif task=='shape':
        prompt=common+'先写每步 action 和 tag，再判断 shape。步骤执行顺序不等于依赖。若交换先后仍可完成，两步独立。若后步需要前步的数值，则串行。两个独立结果都作为第三步输入才是汇合。'
        node=obj(action=S,tag=enum(tax.LABELS))
        schema=obj(cue=S,nodes=dict(type='array',items=node,minItems=1,maxItems=3),shape=enum(SHAPES))
    else:raise ValueError(task)
    prompt+='\n'+'\n'.join(k+'：'+v for k,v in tax.LABELS.items())
    body['messages'][0]['content']=prompt+'\n'+json.dumps(dict(题干=q['stem'],选项=q['options']),ensure_ascii=False)
    body['response_format']['schema']=schema
    body['max_tokens']=320
    return body
def main(task):
    real,probes=samples()
    qs=real if task=='single' else real+probes
    dest=ROOT/task
    dest.mkdir(exist_ok=True,parents=True)
    spec=read(C/'B-hold/spec.json')
    assert sha(WEIGHTS)==spec['weights'] and sha(ITEMS)==spec['items']
    conf=dict(weights=spec['weights'],items=spec['items'],ids=[q['id'] for q in qs],
        hashes={f:sha(Path(f)) for f in ['edu_graph.py','edu_split.py','edu_taxonomy.py','edu_generation.py','edu_graph.md','edu_graph_ref.json']})
    if (dest/'spec.json').exists():assert read(dest/'spec.json')==conf
    else:save(dest/'spec.json',conf)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(75))
    with (dest/'server.log').open('a') as log:
        proc=subprocess.Popen(spec['cmd'],stdout=log,stderr=subprocess.STDOUT)
        old=base.ROOT,base.build
        try:
            for _ in range(120):
                if proc.poll() is not None:raise RuntimeError('server stopped')
                try:
                    if requests.get(URL+'/health',timeout=2).ok:break
                except requests.RequestException:pass
                time.sleep(1)
            else:raise TimeoutError('startup')
            base.ROOT,base.build=ROOT,build
            with cf.ThreadPoolExecutor(8) as pool:rows=list(pool.map(base.send,[(q,task) for q in qs]))
            save(dest/'rows.json',rows)
        finally:
            base.ROOT,base.build=old
            proc.terminate()
            try:proc.wait(15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':main(sys.argv[1])

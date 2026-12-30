"""C23 separates dependency shape, minimal operations and nonredundant skill labels."""
import edu_graph as g
from edu_graph import (ROOT,base,tax,read,save,Path,SHAPES,json,S,obj,enum,sys)
NEW={
'single':['图书角有25本书，借走8本，还剩几本？','买6盒彩笔，每盒7支，共有几支？','把42块饼干平均放进7个袋子，每袋几块？'],
'chain':['6盒笔每盒9支，送掉7支，还剩多少支？','书架原有18本书，添入12本后平均摆在5层，每层几本？','操场一圈长300米，小雨跑了4圈，离目标1500米还差多少米？'],
'parallel':['甲班有3组每组8人，乙班有4组每组7人。甲班、乙班各有多少人？','小红买12元的笔付20元，小明买9元的本付15元。两人各找回多少钱？','甲车2小时每小时行60千米，乙车3小时每小时行45千米。两车各行了多远？'],
'merge':['买3本每本6元的书和4支每支2元的笔，一共花多少元？','甲车行了3小时每小时70千米，乙车行了2小时每小时60千米。甲车比乙车多行多少千米？','红球有4袋每袋8个，蓝球有5袋每袋6个，两种球共有几个？']}
def new():
    return [dict(id=-201-i,stem=s,options={}) for i,s in enumerate(sum(NEW.values(),[]))]
def build(q,t):
    if t=='hard':return g.build(q,'shape')
    if t!='plan':raise KeyError(t)
    text=('三年级数学教研。摘一段题面连续原文 cue。只分析一种常规最短解法。shape 表示计算结果的直接依赖。'
          '单个运算、直接回忆或单一判断都选单步。每个独立算式为一步。若第二步需要第一步的结果，选两步串行；若要求两个互不依赖的答案，选两步独立；'
          '若两个互不依赖的结果一起参与第三步，选两步独立后汇合。不能把读题、列式、写答案、匹配选项或验证凑成新步骤。'
          'actions 按形态给出对应数量的操作短语，单步只给一个，最多三步。'
          'primary 选核心操作。secondary 默认为无，只有需要另一种不可替代的技能才填。相同计算的重复、选择选项不算额外技能。\n'
          +'\n'.join(k+'：'+v for k,v in tax.LABELS.items()))
    body=tax.build(q,'forward')
    body['messages'][0]['content']=text+'\n'+json.dumps(dict(题干=q['stem'],选项=q['options']),ensure_ascii=False)
    schema=obj(cue=S,shape=enum(SHAPES),actions=dict(type='array',items=S,minItems=1,maxItems=3),
               primary=enum(tax.LABELS),secondary=enum(['无']+list(tax.LABELS)))
    body['response_format']['schema']=schema
    body['max_tokens']=260
    return body
from edu_graph import C,WEIGHTS,ITEMS,sha,signal,subprocess,cf,requests,URL,time
def main(task):
    real,probes=g.samples()
    qs=new() if task=='hard' else real+probes+new()
    dest=ROOT/task
    dest.mkdir(exist_ok=True,parents=True)
    spec=read(C/'B-hold/spec.json')
    assert sha(WEIGHTS)==spec['weights'] and sha(ITEMS)==spec['items']
    conf=dict(weights=spec['weights'],items=spec['items'],ids=[q['id'] for q in qs],
        hashes={f:sha(Path(f)) for f in ['edu_plan.py','edu_plan.md','edu_graph.py','edu_split.py','edu_taxonomy.py','edu_generation.py','edu_graph.md','edu_graph_ref.json']})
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

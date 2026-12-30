"""C21. Same transport as C20, two fixed orderings in separate processes."""
import edu_split as base
from edu_split import (read,save,sha,Path,ROOT,C,WEIGHTS,ITEMS,groups,json,obj,enum,S,
                       signal,sys,subprocess,cf,requests,URL,time)
LABELS=dict(zip(base.TAGS,[
'直接回忆约定、公式或常识','区分概念、定义、性质及反例','按朝向判断相对或相反方向',
'将同一量换成另一单位后求值','关键在进位、退位或借位','决定先算什么或填运算符',
'把情境或未知量关系翻译成式子','连续使用多个计算结果','估大小、选合适量级或比较两个量',
'上下限、取整、端点、最大最小','集合交并中扣除重复部分','按类别逐一列出不遗漏的可能',
'立体视图、旋转或图形位置','日历、时间跨度、闰年或周期','倒推、验算或代入检验',
'直接依规则完成常规算术','以上均不适用']))
def build(q,task):
    body=base.request(q,'B')
    labels=list(LABELS)
    if task=='reverse':labels.reverse()
    elif task!='forward':raise KeyError(task)
    prompt=('分析小学数学题，不作答。先摘录题干或选项中一段最能区分题型的连续原文 cue；再用一句话写清解题关键操作 action。'
        '最后依据下列定义选择 primary。优先选题目自身必需的最具体操作，不能用尝试选项的方法取代原题技能。'
        '不要只凭题中出现的名词归类。若只是直接套用运算规则，不推断存在枚举。\n'
        +'\n'.join(k+'：'+LABELS[k] for k in labels))
    body['messages'][0]['content']=prompt+'\n'+json.dumps(dict(题干=q['stem'],选项=q['options']),ensure_ascii=False)
    body['response_format']['schema']=obj(cue=S,action=S,primary=enum(labels))
    body['max_tokens']=180
    return body

def main(task):
    dest=ROOT/task
    dest.mkdir(exist_ok=True,parents=True)
    spec=read(C/'B-hold/spec.json')
    assert sha(WEIGHTS)==spec['weights'] and sha(ITEMS)==spec['items']
    assert sha(Path('edu_skill_rubric.json'))==sha(ROOT/'edu_skill_rubric.json')
    conf=dict(base=sha(Path('edu_split.py')),code=sha(Path(__file__)),weights=spec['weights'],
              items=spec['items'],rubric=sha(ROOT/'edu_skill_rubric.json'),task=task)
    if (dest/'spec.json').exists():assert read(dest/'spec.json')==conf
    else:save(dest/'spec.json',conf)
    sets=groups()
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(75))
    with (dest/'server.log').open('a') as log:
        proc=subprocess.Popen(spec['cmd'],stdout=log,stderr=subprocess.STDOUT)
        original=base.build
        try:
            for _ in range(120):
                if proc.poll() is not None:raise RuntimeError('server stopped')
                try:
                    if requests.get(URL+'/health',timeout=2).ok:break
                except requests.RequestException:pass
                time.sleep(1)
            else:raise TimeoutError('startup')
            base.build=build
            with cf.ThreadPoolExecutor(8) as pool:
                rows=list(pool.map(base.send,[(q,task) for q in sets['old']+sets['fresh']]))
            save(dest/'rows.json',rows)
        finally:
            base.build=original
            proc.terminate()
            try:proc.wait(15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':main(sys.argv[1])

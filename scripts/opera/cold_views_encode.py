"""Use the original encoder and pooling unchanged, swapping only the query builder."""
import sys
from pathlib import Path
import instruct_embed as base
from instruct_embed import query as original, D, ITEMS, R, WEIGHTS, read, save, digest
import numpy as np

ROOT=R/'cold_views'
PROMPTS={
'process':'Represent the minimum cognitive work needed by a third grader. Distinguish recalling facts, interpreting a representation, executing a routine, and analyzing linked relations. Match problems by prerequisite operations and reasoning order, ignoring story names.',
'load':'Represent obstacles to successful solution by a third grader. Compare reading complexity, irrelevant quantities, translation between words and symbols, number of intermediate results, carrying or borrowing, and unit conversions. Separate language load from arithmetic work.',
'trap':'Represent how a third grader might confuse the correct result with the distractors. Compare missing steps, reversed comparisons, operation choice, place value, and unit mistakes. Focus on the mathematical contrast between alternatives, not their positions.'}

def render(q,k):
    if k in ('process','load'):
        body=original(q,True,False)
    else:
        opts=q['options']
        right=opts[q['answer']]
        wrong=sorted(v for a,v in opts.items() if a!=q['answer'])
        body='题目：'+q['stem']+'\n知识点：'+'、'.join(q['kcs'])+'\n正确项：'+right+'\n干扰项：'+' ｜ '.join(wrong)
    return body if k=='clean' else f'Instruct: {PROMPTS[k]}\nQuery: {body}'

def main(k):
    folder=ROOT/k
    folder.mkdir(parents=True,exist_ok=True)
    spec=dict(view=k,wrapper=digest(Path(__file__)),encoder=digest(Path(base.__file__)),
              plan=digest(Path('cold_views.md')),weights=digest(WEIGHTS/'model.safetensors'))
    assert spec['weights'].lower()==next(t['Sha256'] for t in read(D/'files.json')['Data']['Files'] if t['Path']=='model.safetensors').lower()
    if (folder/'spec.json').exists(): assert read(folder/'spec.json')==spec
    else: save(folder/'spec.json',spec)
    base.query=lambda q,whole,guide:render(q,k)
    tok=base.AutoTokenizer.from_pretrained(WEIGHTS,padding_side='left',local_files_only=True)
    model=base.AutoModel.from_pretrained(WEIGHTS,dtype=base.torch.bfloat16,local_files_only=True).eval().to('cuda')
    base.encode(model,tok,folder,True,k!='clean')
    m=read(folder/'manifest.json')
    assert m['sha256']==digest(folder/'question_embeddings_overall.npy')
    assert read(folder/'inputs.json')==[render(q,k) for q in read(ITEMS/'items.json')]
if __name__=='__main__':main(sys.argv[1])

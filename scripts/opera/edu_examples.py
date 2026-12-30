"""Deliberately selected examples only. Pins cover full unmodified model responses."""
from edu_generation import C, ITEMS, read, save, sha
from pathlib import Path

def export():
    allq=read(ITEMS)
    cards=[]
    for spec in read(Path('edu_examples.json')):
        i=spec['id']
        d=C/spec['source']/str(i)
        ref=read(d/'response.json')
        assert sha(d/ref['raw'])==spec['sha']
        import json
        x=json.loads(read(d/ref['raw'])['choices'][0]['message']['content'])
        q=allq[i]
        assert x['choice']==q['answer']
        card=dict(id=i,source=spec['source'],steps=x['steps'],verification='assistant_selected_example_only')
        if spec['error']:
            key=x['distractor']
            assert key!=q['answer'] and key in q['options']
            card.update(possible_error=dict(option=key,value=q['options'][key],hypothesis=x['mistake']))
        if spec['exercise']:
            card.update(practice=dict(question=x['easier'],answer=x['result']))
        cards.append(card)
    save(C/'examples.json',cards)
if __name__=='__main__':export()

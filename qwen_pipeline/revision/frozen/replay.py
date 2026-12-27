import json, csv, string, sys
from pathlib import Path
import apply_rules, rules
from outcome_parser import parse_answer
codes=dict(zip(string.ascii_uppercase,json.loads(Path(__file__).with_name('choices.json').read_text())[0]))
def predict(source, context, response):
    code=parse_answer(response)[0]
    stage=apply_rules.resolve(source[:650],codes.get(code,''),codes)[0]
    previous=next((k for k,v in codes.items() if stage==v),'')
    return codes.get(rules.classify(source,context,previous)[0],'')
def strict(x):
    return ' '.join(x.casefold().split())
def score(rows):
    assert len(rows)==len({r['id'] for r in rows})==150
    results=[]
    for r in rows:
        source=r['source']
        category=predict(source,r['context'],r['raw'])
        keys=[rules.key(r[k],source,r['context']) for k in ('reference','prediction')]
        results.append((category==r['category'],strict(r['reference'])==strict(r['prediction']),keys[0]==keys[1]))
    return [sum(col) for col in zip(*results)]
if __name__=='__main__':
    print(score(json.loads(Path(sys.argv[1]).read_text())))

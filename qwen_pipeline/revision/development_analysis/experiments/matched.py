import json
a=json.load(open('../Evaluation/retrieval.json'));s=json.load(open('../Evaluation/Frozen150/snapshot/inputs.json'));assert len(a)==150 and set(a)==set(s)
for k,v in a.items():
 v[0]['content']=s[k][0]['content']+'\nFor the concept only,'+v[0]['content'].split('\nFor the concept only,')[1]
 assert 'Three examples' not in v[0]['content'] and 'Candidate names:' in v[1]['content']
json.dump(a,open('matched.json','w'))

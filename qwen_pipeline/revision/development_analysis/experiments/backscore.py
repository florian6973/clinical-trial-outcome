import csv,json,collections
def read(s):return json.load(open(s+'.json'))
def n(t):return ' '.join(t.lower().split())
dis=set(read('disorders'));lookup=read('trainlookup')
ids=read('ids')
runs={x['case']:x['raw'].strip()[:1] for x in map(json.loads,open('Qwen3-4B-Instruct-2507-4bit_codes.jsonl'))}
assert len(runs)==len(ids)
with open('Backoff.csv','w') as f:
 w=csv.writer(f);w.writerow(['Dataset','Scope','Previously seen in COMETA train','n','Rank1','Qwen','Train then Qwen','Train then Qwen percent','Top8 or lookup'])
 for task in ['cometa','liu']:
  z=read(task+'-rank');keys={v:k for k,v in ids.items() if k.startswith(task)}
  b=read(task)
  for scope in (['all','disorders'] if task=='cometa' else ['all']):
   for seen in ['either','yes','no']:
    rows=[x for x in b if (scope=='all' or x[1] in dis) and (seen=='either' or (n(x[0]) in lookup)==(seen=='yes'))]
    first=correct=back=possible=0
    for t,g,*_ in rows:
     choices=list(z[t]);s=runs.get(keys.get(t),'1');j=int(s)-1 if s in list('12345678') else 0
     if not choices:choices=['']
     y=choices[j if j<len(choices) else 0]
     first+=choices[0]==g;correct+=y==g;back+=lookup.get(n(t),y)==g;possible+=g in choices or lookup.get(n(t))==g
    w.writerow([task,scope,seen,len(rows),first,correct,back,round(100*back/len(rows),1),possible])

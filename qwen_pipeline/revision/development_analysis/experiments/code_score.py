import json,csv,glob
def read(x):return json.load(open(x+'.json'))
s=read('ids');dis=set(read('disorders'))
files=glob.glob('*_codes.jsonl')+glob.glob('*_trial.jsonl')
runs={}
for f in files:
 b={x['case']:x['raw'].strip()[:1] for x in map(json.loads,open(f))}
 if len(b)==len(read(f.split('_')[-1].split('.')[0])):runs[f]=b
with open('Condition_summary.csv','w') as f:
 w=csv.writer(f);w.writerow(['Source','Unit','Method','Match','n','Percent'])
 for task in ['liu','cometa']:
  data=read(task);rank=read(task+'-rank');keys={v:k for k,v in s.items() if k.startswith(task)}
  groups={'all rows':data,'distinct terms':list(dict.fromkeys(tuple(x[:2]) for x in data))}
  if task=='cometa':
   for unit in list(groups):groups['disorder '+unit]=[x for x in groups[unit] if x[1] in dis]
  else:groups['integer IDs only']=[x for x in data if x[1].isdigit()]
  for name,b in groups.items():
   methods=['TFIDF','Top 8 coverage']+[k for k in runs if task=='liu' or 'trial' not in k]
   for method in methods:
    hit=0
    for t,g,*_ in b:
     c=list(rank[t]);l=runs.get(method,{}).get(keys.get(t),'1')
     j=int(l)-1 if l and l in '12345678' else 0
     hit+=g in c if method=='Top 8 coverage' else c[j if j<len(c) else 0]==g if c else False
    row=[task,name,method,hit,len(b),round(hit*100/len(b),1)];w.writerow(row);print(*row)

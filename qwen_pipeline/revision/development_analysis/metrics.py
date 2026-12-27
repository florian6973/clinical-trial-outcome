import csv,json,math,statistics,sys,re,string
from pathlib import Path
from collections import Counter
base=Path(sys.argv[1]);ev=base/'Evaluation';c=base/'CategoryStudy'
def read(p):return json.load(open(p))
def norm(v):return ' '.join((v or '').lower().split())
def cat(v):
 x=norm(v)
 return {'signs, symptoms and pain':'symptoms/pain','mental health and cognitive outcomes':'mental health outcomes'}.get(x,x)
def parse(t):
 s=[x.strip(' \t*`|') for x in t.strip().splitlines() if x.strip() and not x.strip().startswith('```')]
 if len(s)>1 and norm(s[0]).replace(' ','')=='concept|category|assessment':s=s[1:]
 if len(s)!=1:return ['','','']
 fields=s[0].split('|')
 if len(fields)!=3:return ['','','']
 return [re.sub('^'+name+r'\s*:\s*','',x.strip(' \t*`'),flags=re.I).strip(' \t*`') for name,x in zip(('concept','category','assessment'),fields)]
rows=list(csv.DictReader(open(base/'OptionA/Private/data.csv')))
ids=[x['case'] for x in rows]
assert len(set(ids))==len(rows)==150
ref=[norm(x['reference']) for x in rows];gold=[cat(x['category']) for x in rows]
def outputs(pattern):
 f,=c.glob(pattern)
 v={r['case']:r['raw'] for r in map(json.loads,open(f))}
 assert set(v)==set(ids)
 return [v[i] for i in ids]
def wil(h,n):
 p=h/n;z=1.96;a=p+z*z/(2*n);b=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n));d=1+z*z/n
 return [round(100*x,1) for x in (p,(a-b)/d,(a+b)/d)]
metrics=[]
def add(method,task,values,g):
 h=sum(x==y for x,y in zip(values,g));n=len(g);assert len(values)==n
 macro=round(statistics.mean(2*sum(x==y==k for x,y in zip(values,g))/(g.count(k)+values.count(k)) for k in set(g)),3) if task=='Category' else ''
 metrics.append([method,task,h,n,*wil(h,n),macro])
pred=read(ev/'predictions.json');ext=read(ev/'extended.json')
for label,m in [('Archive','Archive'),('7B zero-shot','Qwen7_base'),('32B zero-shot','Qwen32_base'),('32B candidates + examples','Qwen32_retrieval')]:
 add(label,'Concept',[norm(pred[i][m][0]) for i in ids],ref)
 add(label,'Category',[cat(pred[i][m][1]) for i in ids],gold)
add('Refined workflow','Concept',[norm(x['frozen']) for x in rows],ref)
for method in ['BGE139','TFIDF139','Fusion']:
 choices=[]
 for i in ids:
  if method=='Fusion':
   votes=Counter()
   for v in ext[i].values():
    for j,x in enumerate(v):votes[norm(x)]+=1/(10+j)
   choices.append([u for u,v in votes.most_common(5)])
  else:choices.append(list(map(norm,ext[i][method])))
 add(method,'Concept',[x[0] for x in choices],ref)
 add(method,'Coverage',[g if g in x else '' for x,g in zip(choices,ref)],ref)
cats=dict(zip(string.ascii_uppercase,read(ev/'choices.json')[0]))
methods={}
for size in ['14B','32B','4B']:
 for prompt in ['calibrated','category']:
  l=size+' '+prompt
  methods[l]=[cat(cats.get(v.strip().split()[0],'')) for v in outputs('*-'+size+'-*_'+prompt+'.jsonl')]
  add(l,'Category',methods[l],gold)
allvotes=[*methods.values(),*[ [cat(pred[i][m][1]) for i in ids] for m in ['Qwen32_base','Qwen32_retrieval','Qwen7_base']]]
add('Nine-way vote','Category',[Counter(v).most_common(1)[0][0] for v in zip(*allvotes)],gold)
if '--preview' not in sys.argv:
 m=[parse(t) for t in outputs('*_matched.jsonl')]
 assert all(x[1]['content']==read(ev/'retrieval.json')[k][1]['content'] for k,x in read(c/'matched.json').items())
 add('32B candidates only','Concept',[norm(x[0]) for x in m],ref)
 add('32B candidates only','Category',[cat(x[1]) for x in m],gold)
 with open('Paired.csv','w') as f:
  w=csv.writer(f);w.writerow(['Task','Both correct','Only without examples','Only with examples','Neither correct'])
  for j,g,fn,label in [(0,ref,norm,'Concept'),(1,gold,cat,'Category')]:
   b=Counter((fn(x[j])==y,fn(pred[k]['Qwen32_retrieval'][j])==y) for x,y,k in zip(m,g,ids))
   w.writerow([label,b[1,1],b[1,0],b[0,1],b[0,0]])
 add('14B full guide','Category',[cat(cats.get(v.strip().split()[0],'')) for v in outputs('*_manual.jsonl')],gold)
 print('missing matched',sum(not x[0] for x in m))
with open('Comparison.csv','w') as f:
 w=csv.writer(f);w.writerow(['Method','Task','Correct','Total','Percent','Low','High','MacroF1']);w.writerows(metrics)

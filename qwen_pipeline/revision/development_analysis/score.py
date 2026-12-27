"""Run python3 score.py PRIVATE_INPUT_DIRECTORY. Output contains aggregate statistics only."""
import csv,json,math,sys,collections
from pathlib import Path
base=Path(sys.argv[1])
data=list(csv.DictReader(open(base/'data.csv',encoding='utf8')))
v=json.load(open(base/'index139.json'))
assert len(data)==len(set(x['case'] for x in data))==150 and len(v)==139
def norm(x):return ' '.join(x.lower().split())
def cat(x):
 return {'signs, symptoms and pain':'symptoms/pain','mental health and cognitive outcomes':'mental health outcomes'}.get(norm(x),norm(x))
def rate(name,flags):
 n=len(flags);s=sum(flags);p=s/n;z=1.96;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n));c=p+z*z/(2*n);d=1+z*z/n
 print(f'{name},{s},{n},{100*p:.1f},{100*(c-h)/d:.1f},{100*(c+h)/d:.1f}')
print('comparison,matches,n,percent,wilson_low,wilson_high')
pool={norm(y) for _,y in v}
for pair in sorted(set(x['pair'] for x in data)):
 b=[x for x in data if x['pair']==pair]
 assert len(b)==50
 for f in ['concept','category','assessment']:
  rate(pair+' '+f,[norm(x[f+'0'])==norm(x[f+'1']) for x in b])
for m in ['Title_concept','Prefix_concept','lexical','embedding','Archive_concept','Qwen32_base_concept','Qwen32_retrieval_concept','raw','frozen']:
 rate(m,[norm(x[m])==norm(x['reference']) for x in data])
for m in ['Archive','Qwen32_base','Qwen32_retrieval']:
 for f in ['category','assessment']:
  rate(m+' '+f,[cat(x[m+'_'+f])==cat(x[f]) for x in data])
rate('Before reference reconciliation',[norm(x['frozen'])==norm(x['original']) for x in data])
for known in [True,False]:
 b=[x for x in data if (norm(x['reference']) in pool)==known]
 rate('Represented '+str(known),[norm(x['reference'])==norm(x['frozen']) for x in b])
 rate('AI full '+str(known),[x['semantic']=='Full' for x in b])
rate('AI full',[x['semantic']=='Full' for x in data])
e=json.load(open(base/'extended.json'))
for m in ['TFIDF139','BGE139']:
 for s in [data,[x for x in data if norm(x['reference']) in pool]]:
  rate(m+' top five',[norm(x['reference']) in list(map(norm,e[x['case']][m])) for x in s])
for who in ['Florent','Patrick']:
 sub=[x for x in data if who in x['pair']]
 for field in ['concept','category','assessment']:
  rate(who+' archive '+field,[norm(x[field+str(x['pair'].split(' / ').index(who))])==norm(x['Archive_'+field]) for x in sub])
rate('Represented excluding AUC and Cmax',[norm(x['reference'])==norm(x['frozen']) for x in data if norm(x['reference']) in pool and not norm(x['reference']).endswith(('(auc)','(cmax)'))])

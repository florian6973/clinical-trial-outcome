import numpy as np,re,csv,collections,itertools,math
from collections import Counter
import sys
data=sorted(csv.DictReader(open(sys.argv[1])),key=lambda x:x['case'])
assert len(set(x['case'] for x in data))==len(data)==150
def norm(x):return ' '.join(x.lower().split())
def f1(x,y):
 a,b=[Counter(re.findall(r'\w+',norm(s))) for s in [x,y]]
 return 2*sum((a&b).values())/(sum(a.values())+sum(b.values()))
def ci(a,n):
 z=1.96;p=a/n;w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n));m=p+z*z/(2*n)
 return '/'.join(f'{100*(m+i*w)/(1+z*z/n):.1f}' for i in [-1,1])
def record(x,i):
 g=x['concept'+str(i)];v=[x[k+'_concept'] for k in ['Archive','Title','Prefix']]
 return [norm(z)==norm(g) for z in v]+[norm(x['Archive_'+s])==norm(x[s+str(i)]) for s in ['category','assessment']]+[f1(z,g) for z in v]
y=np.array([[record(x,i) for i in range(2)] for x in data])
pairs=sorted(set(x['pair'] for x in data))
gen=np.random.default_rng(20261222)
ix=np.hstack([gen.choice([j for j,x in enumerate(data) if x['pair']==pair],size=(10000,50)) for pair in pairs])
print('total',y.sum((0,1)),np.percentile(y.mean(1)[ix,:5].mean(1)*100,[2.5,97.5],axis=0))
fields=['concept','title','prefix','category','assessment']
with open('registry_agreement.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['field','reviewer','matches','n','lower95_pct','upper95_pct','method'])
 for who,who_id in [('James','JB'),('Florent','FP'),('Patrick','PP')]:
  z=np.array([y[j,x['pair'].split(' / ').index(who)] for j,x in enumerate(data) if who in x['pair']])
  assert len(z)==100
  for field,k in zip(fields,z.sum(0)[:5]):w.writerow([field,who_id,int(k),100,*ci(k,100).split('/'),'Wilson'])
 for field,k,bounds in zip(fields,y.sum((0,1))[:5],np.percentile(y.mean(1)[ix,:5].mean(1)*100,[2.5,97.5],axis=0).T):
  w.writerow([field,'pooled',int(k),300,*[round(x,1) for x in bounds],'paired bootstrap'])

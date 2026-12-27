import json,pickle,collections,re,numpy as np
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
def stem(t):
 def one(x):
  if len(x)>4 and x.endswith('ies'):return x[:-3]+'y'
  if len(x)>3 and x.endswith('s') and not x.endswith(('is','ss','us','as','os')):return x[:-1]
  return x
 return ' '.join(sorted(one(w) for w in norm(t).split() if w not in ('of','the','and','a','in','with')))
c='../CategoryStudy/'
ids,names,pref,vec=pickle.load(open(c+'tf.pkl','rb'));a=load_npz(c+'tf.npz')
queries=sorted(set(json.load(open(c+'liu-rank.json')))|set(json.load(open(c+'cometa-rank.json'))))
words=[stem(n) for n in names]
v=TfidfVectorizer(dtype=np.float32);b=v.fit_transform(words).T.tocsr()
print(len(queries),flush=True)
out={}
for i in range(0,len(queries),32):
 qs=queries[i:i+32]
 x=vec.transform(list(map(norm,qs)))@a;y=v.transform(list(map(stem,qs)))@b
 for j,q in enumerate(qs):
  r=x[j]*.65+y[j]*.35
  target=stem(q);d={}
  for k in np.argsort(-r.data,kind='stable')[:260]:
   p=r.indices[k];code=ids[p]
   score=float(r.data[k])+.24*(words[p]==target and bool(target))+.4*(names[p]==norm(q))+.04*(norm(pref[code])==names[p])
   if code not in d or score>d[code][0]:d[code]=[round(score,5),pref[code],names[p]]
  out[q]=sorted([[k,*z] for k,z in d.items()],key=lambda z:-z[1])[:40]
 if i%640==0:print(i,flush=True)
json.dump(out,open('top40.json','w'))

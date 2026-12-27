import re,collections,json,sys
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from scipy.sparse import save_npz,load_npz
import pickle
def norm(s):return ' '.join(re.findall('[a-z0-9]+',s.lower()))
if __name__=='__main__':
 ids=[];names=[];preferred={}
 for l in open('terms.txt'):
  i,t=l.strip().split('||',1)
  preferred.setdefault(i,t)
  if not re.search(r' \([a-z ]+\)$',t) or preferred[i]==t:
   ids.append(i);names.append(norm(t))
 print(len(names),len(preferred),flush=True)
 vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,3),dtype=np.float32)
 a=vec.fit_transform(names).T.tocsr()
 save_npz('tf.npz',a)
 pickle.dump((ids,names,preferred,vec),open('tf.pkl','wb'))

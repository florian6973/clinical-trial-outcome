from index import *
which=sys.argv[1]
queries=json.load(open(which+'.json'));q=sorted({x[0] for x in queries})
ids,names,pref,vec=pickle.load(open('tf.pkl','rb'));a=load_npz('tf.npz')
s=vec.transform(list(map(norm,q)))
out={};matches={}
for j,t in enumerate(q):
 r=(s[j]@a).toarray().ravel()
 top=np.argpartition(-r,100)[:100]
 d={}
 for pos in sorted(top,key=lambda i:(-r[i],i)):
  if r[pos]>0 and ids[pos] not in d:d[ids[pos]]=[pref[ids[pos]],names[pos],round(float(r[pos]),4)]
  if len(d)==8:break
 out[t]=d
 matches[t]=[i for i in d if d[i][1]==norm(t)]
json.dump(out,open(which+'-rank.json','w'))
print(which,len(q),len(queries),sum(bool(matches[x]) for x in q))
for b in (queries,list(set((x[0],x[1]) for x in queries))):
 print(len(b),sum(x[1] in pref for x in b),*[sum(x[1] in list(out[x[0]])[:n] for x in b) for n in [1,5,8]])

import json,csv,glob,collections,re,string,sys
from pathlib import Path
def read(f):return json.load(open(f+'.json'))
def load(key):
 f,=glob.glob('*_'+key+'.jsonl');a=list(map(json.loads,open(f)));b={r['case']:r['raw'].strip() for r in a}
 assert len(a)==len(b) and set(b)==set(read(key))
 return b
def norm(s):return ' '.join(s.lower().split())
c='../CategoryStudy/'
report=[]
def add(task,method,x,g,base):
 s=[i==j for i,j in zip(x,g)];b=[i==j for i,j in zip(base,g)]
 assert len(x)==len(g)==len(base)
 counts=[sum(a and not z for a,z in zip(s,b)),sum(z and not a for a,z in zip(s,b))]
 report.append([task,method,sum(s),len(s),round(sum(s)*100/len(s),1),*counts]);print(*report[-1])
if 'out' in sys.argv:
 answers=load('verify')
 cats=read('../Evaluation/choices')[0]
 def cat(x):return {'Signs, Symptoms and Pain':cats[10],'Mental Health and Cognitive Outcomes':cats[11]}.get(x,x)
 rows=list(csv.DictReader(open('../OptionA/Private/data.csv')))
 ids=[r['case'] for r in rows];assert set(ids)==set(answers) and len(ids)==150
 old=list(csv.DictReader(open(c+'Category_review.csv',encoding='utf-8-sig')))
 print(list(old[0]))
 assert len(old[0])==12
 base={r['Case']:collections.Counter(list(r.values())[3:]).most_common(1)[0][0] for r in old}
 catbase=[base[k] for k in ids];ref=[cat(r['category']) for r in rows]
 assert sum(g==b for g,b in zip(ref,catbase))==107
 concept=[norm(r['reference']) for r in rows];frozen=[norm(r['frozen']) for r in rows]
 assert sum(g==b for g,b in zip(concept,frozen))==92
 out=[answers[k].split('|',1) if answers[k].count('|')==1 and len(answers[k].splitlines())==1 else ['',''] for k in ids]
 codes=[dict(zip(string.ascii_uppercase,cats)).get(x[0].strip(),'') for x in out]
 names=[norm(x[1]) if len(x)==2 else '' for x in out]
 print('invalid',codes.count(''),names.count(''))
 add('Category','Nine-way vote',catbase,ref,catbase);add('Category','Qwen32 verifier',codes,ref,catbase)
 add('Name','Frozen',frozen,concept,frozen);add('Name','Qwen32 verifier',names,concept,frozen)
 supporting=read('../Evaluation/predictions')
 gate=[v if v and sum(norm(supporting[k][m][0])==v for m in ['Qwen32_base','Qwen32_retrieval','Qwen7_base','Archive'])>=2 else old for k,v,old in zip(ids,names,frozen)]
 add('Name','Verifier with two supporting predictions',gate,concept,frozen)
 vote_counts={r['Case']:collections.Counter(list(r.values())[3:]) for r in old}
 guarded=[v if v and vote_counts[k][old]<5 else old for k,v,old in zip(ids,codes,catbase)]
 add('Category','Verify only without majority',guarded,ref,catbase)
 with open('outcome_audit.csv','w') as f:
  w=csv.writer(f);w.writerow(['ID','Category reference','Prior vote','Verified category','Name reference','Frozen','Verified name']);w.writerows(zip(ids,ref,catbase,codes,concept,frozen,names))
top=read('top40');lookup=read(c+'trainlookup');dis=set(read(c+'disorders'))
prev={read(c+'ids')[r['case']]:r['raw'].strip()[:1] for r in map(json.loads,open(c+'Qwen3-4B-Instruct-2507-4bit_codes.jsonl'))}
if 'end' in sys.argv:
 answers=load('check');short=read('short');print('invalid selections',sum(v not in list(string.ascii_uppercase[:len(short[q])]) for q,v in answers.items()))
for task in ['liu','cometa']:
 data=read(c+task);ranks=read(c+task+'-rank')
 def baseline(t):
  options=list(ranks[t]) or [''];v=prev.get(t,'1');j=int(v)-1 if v in list('12345678') else 0
  return options[0] if task=='liu' else lookup.get(norm(t),options[j if j<len(options) else 0])
 for subset in (['all','unique'] if task=='liu' else ['all','disorder','familiar','unfamiliar']):
  a=data if subset=='all' else list(dict.fromkeys(tuple(r[:2]) for r in data)) if subset=='unique' else [r for r in data if r[1] in dis and (subset=='disorder' or (norm(r[0]) in lookup)==(subset=='familiar'))]
  title=task+' '+subset;ts=[r[0] for r in a];g=[r[1] for r in a];b=[baseline(t) for t in ts]
  def pool(t):return [r[0] for r in top[t]] or ['']
  def use(t,p):return lookup.get(norm(t),p) if task=='cometa' else p
  add(title,'Prior',b,g,b)
  add(title,'Hybrid lexical',[use(t,pool(t)[0]) for t in ts],g,b)
  add(title,'Coverage@40',[y if y in pool(t) or use(t,'')==y else '' for t,y in zip(ts,g)],g,b)
  if 'end' in sys.argv:
   def select(t):
    opts=short.get(t,pool(t));v=answers.get(t,'A')
    return use(t,opts[ord(v)-65 if v in list(string.ascii_uppercase[:len(opts)]) else 0])
   add(title,'Coverage sent or bypassed',[y if y in short.get(t,pool(t)[:1]) or use(t,'')==y else '' for t,y in zip(ts,g)],g,b)
   add(title,'PubMedBERT rerank',[use(t,short.get(t,pool(t))[0]) for t in ts],g,b)
   if subset=='all':
    with open(task+'_audit.csv','w') as file:
     w=csv.writer(file);w.writerow(['Term','Reference','Prior','Top 40 has reference','Training lookup used','Qwen asked','New prediction'])
     for t,y,z in zip(ts,g,b):
      lookup_used=task=='cometa' and norm(t) in lookup
      w.writerow([t,y,z,y in pool(t),lookup_used,t in short and not lookup_used,select(t)])
   add(title,'Qwen verified',[select(t) for t in ts],g,b)
   add(title,'Change prior on reranker consensus',[select(t) if t in short and select(t)==short[t][0] else z for t,z in zip(ts,b)],g,b)
with open('summary.csv','w') as f:
 w=csv.writer(f);w.writerow(['Task','Method','Correct or covered','N','Percent','Gained','Lost']);w.writerows(report)

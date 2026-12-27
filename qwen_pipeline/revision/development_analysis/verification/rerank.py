import os,json,re,glob,string
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
torch.set_num_threads(3)
p=next((Path.home()/'.cache/huggingface/hub/models--microsoft--BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext/snapshots').iterdir())
tok=AutoTokenizer.from_pretrained(p);model=AutoModel.from_pretrained(p).eval()
top=json.load(open('top40.json'));lookup=json.load(open('../CategoryStudy/trainlookup.json'))
def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
def key(t):return ' '.join(t.lower().split())
liu=set(json.load(open('../CategoryStudy/liu-rank.json')))
todo={q:v for q,v in top.items() if v and norm(q)!=v[0][3] and (q in liu or key(q) not in lookup)}
terms=sorted(set(todo)|{r[3] for v in todo.values() for r in v},key=lambda t:(len(t),t))
print('queries, names',len(todo),len(terms),flush=True)
emb={}
with torch.inference_mode():
 for i in range(0,len(terms),64):
  batch=terms[i:i+64];x=tok(batch,padding=True,truncation=True,max_length=40,return_tensors='pt')
  z=model(**x).last_hidden_state
  mask=x.attention_mask.clone();mask[:,0]=0;mask[torch.arange(len(batch)),x.attention_mask.sum(1)-1]=0
  e=torch.nn.functional.normalize((z*mask.unsqueeze(-1)).sum(1),dim=-1).numpy()
  emb.update(zip(batch,e))
  if i%3200==0:print(i,flush=True)
out={};short={}
for q,rows in todo.items():
 ranks=sorted(rows,key=lambda r:-(r[1]+.55*float(emb[q]@emb[r[3]])))
 short[q]=[r[0] for r in ranks[:12]]
 opts='\n'.join(c+' '+r[2]+(' / '+r[3] if norm(r[2])!=r[3] else '') for c,r in zip(string.ascii_uppercase,ranks[:12]))
 out[q]=[dict(role='system',content='Verify a clinical term against candidate SNOMED CT names. Choose the closest equivalent preserving disease, site, severity and qualifiers. Resolve acronyms, lay terms and spelling errors. Avoid adding unsupported specificity. Options are ranked by similarity. If no better equivalent choose A. Respond with one uppercase letter only.'),dict(role='user',content=q+'\n'+opts+'\nLetter:')]
json.dump(short,open('short.json','w'));json.dump(out,open('check.json','w'))

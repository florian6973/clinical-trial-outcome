"""Generic name selection. No access to reference or scoring files."""
import re,json
from pathlib import Path
def tokens(t):return re.findall('[a-z0-9]+',t.lower())
def key(t):return ' '.join(tokens(t))
def expand(t,choices):
 # align each abbreviation with a longer contiguous phrase in another extraction
 for w in t.split():
  if not re.fullmatch('[a-zA-Z-]{2,12}',w) or sum(c.isupper() for c in w)<2:continue
  a=w.replace('-','').lower()
  for c in choices:
   if '(' in c or len(c.split())>14:continue
   parts=c.split()
   for i in range(len(parts)):
    for j in range(i+2,min(len(parts),i+len(a)+4)+1):
     p=parts[i:j]
     if p[-1].lower() in ('of','the','in','for','and'):continue
     if a not in [''.join(v[0].lower() for v in ' '.join(p).replace('-',' ').split() if v.lower() not in skip) for skip in [(),('of','the','in','for','and')]]:continue
     if key(t.replace(w,' '.join(p)))==key(c):return c
 return t
def choose(t,choices):
 def candidate(x):return next((c for c in choices if key(c)==key(x)),None)
 # Collapse PK windows only with candidate support for the conventional parameter.
 for c in choices:
  if re.match('^AUC[0-9]',t,re.I) and c.lower().endswith('(auc)') and 'concentration' in c.lower() and not re.search(r'\bratio\b| and |/AUC',t,re.I):return c,'PK window'
 u=expand(t,choices)
 if u!=t:return u,'expanded acronym'
 if t.endswith(('(Cmax)','(AUC)')):return t,'protected PK'
 if re.match('^number of ',t,re.I) and re.search(' (during|following|after|before|at) ',t,re.I) and not re.search('participant|patient|subject|person|individual',t,re.I):
  return re.split(' (?:during|following|after|before|at) ',t[10:],flags=re.I)[0],'event counts'
 if re.search(' time$',t,re.I):
  u=candidate('time to '+t[:-5])
  if u:return u,'duration form'
 # When another extractor supplies a matching core, drop setting, unit, procedure and summary wording.
 x=re.sub('^(?:average|mean|median|all-cause|subjective) ','',t,flags=re.I)
 x=re.sub(r'\s+\([a-zA-Z0-9%/.]+\)$','',x)
 if x!=t and '(' in x:return t,'protected instrument'
 x=re.sub(r' (?:improvement|worsening|change|reduction|increase|decrease)(?: in .*)?$','',x,flags=re.I)
 x=re.sub(r' (?:during|following|after|before|at|measured by|response to) .*$','',x,flags=re.I)
 x=re.sub(r' total score$',' score',x,flags=re.I)
 if x!=t and candidate(x) and not re.search(r'response|event|level|volume|\btime to\b',x,re.I):return candidate(x),'candidate core'
 for c in choices:
  if len(tokens(c))<2 or key(t)==key(c):continue
  if key(t).startswith(key(c)+' of ') and re.search(r'\b(result|outcome|concentration|level|measurement)$',c,re.I):return c,'measurement context'
  if re.search('from baseline',t,re.I) and key(c)==key(choices[0]) and set(tokens(re.split(r'\bchange\b',t,flags=re.I)[0]))<=set(tokens(c)):return c,'baseline core'
  if re.match(r'number of ',t,re.I) and c.lower().endswith(' use') and key(t).endswith(key(c[:-4])):return c,'utilization'
  if key(t).endswith(' concentration') and key(t)[:-14]==key(c) and not re.search('[0-9]',c):return c,'analyte form'
 # standard morphology
 x=t
 x=re.sub(r'^(.+) related to ([a-z-]+)$',r'\2-related \1',x,flags=re.I)
 x=re.sub(r'\bevent$','events',x,flags=re.I) if not re.search('time to|first|last|onset|until',x,re.I) else x
 x=re.sub(r'^([\w-]+) and ([\w-]+) score$',r'\1 and \2 scores',x,flags=re.I) if len(re.findall(r'\d',x))>=2 else x
 x=re.sub(r'^(.+?) score by (.+ (?:scale|index|questionnaire|inventory|test))$',r'\2 score',x,flags=re.I)
 return x,'syntax' if x!=t else 'unchanged'
def run():
 d=Path('../Retrieval2')
 a=json.load(open(d/'naming_trial.json'));p=json.load(open(d/'prompts.json'))
 assert set(a)==set(p) and len(a)==150
 z={k:choose(t,json.loads(p[k][1]['content'].split('Candidates: ')[-1])) for k,t in a.items()}
 Path('outputs.json').write_text(json.dumps(z,indent=1))
if __name__=='__main__':run()

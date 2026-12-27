import json
from pathlib import Path
s={};ids={}
for task in ['liu','cometa']:
 d=json.load(open(task+'-rank.json'))
 for i,(q,c) in enumerate(d.items()):
  if not c:continue
  if list(c.values())[0][1]== ' '.join(__import__('re').findall('[a-z0-9]+',q.lower())):continue
  k=task+str(i);ids[k]=q
  prompt="""Map a clinical condition or health term to a SNOMED CT concept. Choose the most specific equivalent, preserving type, anatomical site, disease and qualifiers. Interpret abbreviations and spelling variants. Select one of the options by number. Answer with a single digit only. If uncertain use 1."""
  opts='\n'.join(str(j+1)+' '+name+' ['+term+']' for j,(name,term,_) in enumerate(c.values()))
  s[k]=[dict(role='system',content=prompt),dict(role='user',content=q+'\n'+opts+'\nAnswer:')]
print(len(s))
Path('codes.json').write_text(json.dumps(s));Path('ids.json').write_text(json.dumps(ids))

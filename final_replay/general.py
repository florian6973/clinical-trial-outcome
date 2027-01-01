"""Pilot on saved candidates. No case identifiers or reference labels as inputs."""
import re, collections, unicodedata
def norm(s): return ' '.join(unicodedata.normalize('NFC',s).casefold().split())
def words(s):return re.findall(r"[a-z0-9]+|[^\w\s]",norm(s))
def select(m,source):
 t,d=source.split('\nTrial:')[0].split('\nDescription: ',1)
 t=norm(t.removeprefix('Outcome: ')); d=norm(d)
 h=m['hybrid']; x=norm(h)
 forms=[norm(m[k]) for k in 'hybrid concept precise retrieval general base few verify'.split() if m.get(k)]
 votes=collections.Counter(forms)
 if re.search(r'[<>≤≥=]|\b(?:threshold|cutoff|per|ratio|accuracy|error)\b',x):return h,'preserve defining detail'
 # Expand an abbreviated instrument when the title defines it and the scale domain is retained.
 for v,count in votes.most_common():
  if count<3:continue
  for ab in re.findall(r'\(([a-z][a-z0-9-]{1,10})\)',t):
   if x.startswith(ab+' ') and v.endswith(' score'):
    prefix=t.split(' ('+ab+')')[0]
    for j in range(2,len(prefix.split())+1):
     long=' '.join(prefix.split()[-j:])
     if v.startswith(long+' ') and v[len(long):].strip()==x[len(ab):].strip().removeprefix('total '):
      return v,'title-defined abbreviation'
  if re.fullmatch(r'use of [a-z]+',t) and d.startswith(v.split()[0]+' to the '+t+' ') and v==v.split()[0]+' to '+t[7:]+' use' and set(x.split())<=set(v.split()):
   return v,'description explicitly defines event'
 # Preserve incidence when the original name is only a noun and the description counts affected participants.
 if t=='incidence of '+x and re.search(r'(percentage|number|proportion) of (participants|patients|subjects) with',d) and re.fullmatch('[a-z]{4,}s',x) and not x.endswith(('ss','is','us','es')):
  return x[:-1]+' occurrence','incident event'
 # Parse a fully enumerated time-to-first composite. Retain the qualifying text in source for review.
 if x.startswith('time to first') and 'composite endpoint' in t and ': ' in t:
  n=re.search(r'(\d+)[ -]point',x)
  items=re.split(r', (?:and |or )?',re.sub(r' \((?:including|excluding) [^()]+\)','',t.split(': ',1)[1].rstrip('.')))
  if 'first' in t and 'any of' in t and n and int(n[1])==len(items) and all(re.fullmatch('[a-z -]+',s) for s in items):
   items=[re.sub(r'\bmi\b','myocardial infarction',re.sub(r'\bcv\b','cardiovascular',s.replace('non-fatal','nonfatal'))) for s in items]
   return 'time to first '+', '.join(items[:-1])+' or '+items[-1],'enumerated composite'
 # Percent extent only if the description explicitly identifies the affected area, disease and units.
 if 'area' in x and 'percentage' in d and 'affected by ' in d:
  for k in range(1,len(x.split())):
   disease=' '.join(x.split()[:k]); extent=' '.join(x.split()[k:])
   if extent in d and re.search(r'affected by (?:[a-z-]+ )?'+re.escape(disease)+r'\b',d) and extent.endswith(' area'):
    return 'percent '+extent+' affected by '+disease,'affected extent with units'
 # Prefer the measured quantity over the measurement method when explicitly linked.
 for v,n in votes.most_common():
  if n>=3 and v.endswith(' percentage') and x==t and d.startswith(t+' measured') and v.replace(' percentage',' %') in d:
   return v,'quantity in description'
 # Strip timing only when other generations independently supply the stem.
 stem=re.split(r' (?:used during|during|from baseline to|at week|at day) ',x)[0]
 if stem!=x and votes[stem]>=2 and len(stem.split())>=2:return stem,'corroborated timing removal'
 # Keep diagnostic modifiers from count titles, requiring alternative support.
 if t.startswith('number of ') and x.startswith('number of ') and votes[t[10:]]>=2 and set(x.split())<set(t.split()):
  return t[10:],'count title with modifiers'
 # Remove a drug name only from a simple exposure measure. Require PK context or agreement.
 match=re.fullmatch(r'([a-z]{2,}\d{2,}|[a-z]+(?:tinib|mab|vir|azole|statin|parin|pril|gliflozin)) ((?:plasma |serum |blood |trough |peak )?concentration|ctrough)',x)
 if match and (x in t or ('pk:' in t and match[1] in t and match[2] in t)):
  q=match[2].replace('ctrough','trough concentration')
  if votes[q]>=2 or ('pk:' in t and any(q in v for v in forms)):return q,'exposure measure without drug'
 # Recover a domain when an abbreviation repeats the instrument rather than naming the domain.
 for z in re.finditer(r'([a-z ]+?) (?:was|is) assessed (?:by|using) (?:a |the |general )?([a-z ]+?) \(([a-z]+)\)',d):
  domain,scale,abbr=z.groups()
  if domain in t and abbr+' '+scale in x:
   y=x.replace(abbr+' '+scale,domain+' '+scale)
   if any(domain+' '+scale in v for v in forms):return y,'domain and instrument'
 # Use an explicitly named assessment for a parenthetical diagnosis.
 z=re.fullmatch(r'(.+) \(([a-z ]+)\)',x)
 if z and x==t and z[1] in d:
  a=re.search(re.escape(z[1])+r' (?:as )?assessed by (the [a-z ]+?) \([a-z-]+\)',d)
  if a and 'assessment' in a[1]:return z[2]+' assessed by '+a[1],'explicit assessment'
 y,n=votes.most_common(1)[0]
 if n<3 or n<=votes[x] or sum(f==n for f in votes.values())>1:return h,'retain'
 a,b=set(words(x)),set(words(y))
 if re.search(r'\b(?:scale|questionnaire|inventory|index|score|test)\b',x) and not re.search(r'\b(?:scale|questionnaire|inventory|index|score|test)\b',y) and not t.endswith('success rate'):return h,'protect instrument'
 if '(' in x or a<b or (x.endswith(' '+y) and y not in t):return h,'protect specificity'
 if not (a&b)-set('the a to from of on in score rate total time'.split()) :return h,'insufficient support'
 if x.endswith(' percentage') and not y.endswith(' percentage') and 'percent' not in d and '%' not in d:return h,'protect unit'
 if n>=4 and (y in t or y in d or y.removesuffix(' score') in t or t in y or x.startswith(y+' ') or y.replace('-',' ') in t):
  return y,'supported plurality'
 return h,'retain'
def standard(k,source,broad=False):
 # Apply to both sides after the existing terminology key. No unordered token equality.
 k=re.sub(' +[-–—] +',' ',norm(k))
 k=re.sub('^in ','',k)
 k=re.sub(r'^(.+) on (.+ (?:task|test|scale|questionnaire|inventory))$',r'\2 \1',k)
 k=re.sub(r'^(.+ (?:expulsion|onset|resolution|discharge|recovery|recurrence|progression)) time$',r'time to \1',k)
 k=re.sub(r'^(sought|received|reported|requested) ([a-z]+) (from|by) ',r'\2 \1 \3 ',k)
 if broad and re.search(r'psychometric|questionnaire|subscale',source.lower()) and not re.search(r'ratio|divided by',source.lower()):
  k=re.sub(r'^([a-z]{4,})/([a-z]{4,}) score$',r'\1 and \2 score',k)
 k=re.sub(r'^([a-z]+) total (urine|plasma|serum|blood) (recovery|concentration|excretion)$',r'total \2 \1 \3',k)
 k=re.sub(r'^(reaching|achieving|attaining) (.+?) (?:target|goal)(?: goal)?$',r'\2 target attainment',k)
 if broad or re.search(r'percentage of (?:subjects|patients|participants|people) (?:reaching|meeting|achieving|attaining) ',source.lower().split('\n')[0]):
  k=re.sub(r'^(.+?) (?:target|goal)(?: goal)? (?:percentage|attainment|achievement)$',r'\1 target attainment',k)
 return k.strip()

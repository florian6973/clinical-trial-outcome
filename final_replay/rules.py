import re
from base import canonical
def classify(source,context,prior):
 s=source.casefold();t=s.splitlines()[0].replace('outcome: ',''); d=s[len(s.splitlines()[0]):]
 has=lambda pattern,text=t:re.search(pattern,text)
 if has(r'\bdvds?\b') and has(r"m[eé]ni[eè]re",context.casefold()) and has('number|count|days'):return 'K','vertigo symptom days'
 if has(r'\bbleeding (events|episodes)\b') and has('h(ae|e)mophilia',context.casefold()) and not has('adverse|safety|treatment.emergent|related to treatment',s):return 'K','disease manifestation'
 if has('quality of vision questionnaire') and not has('quality of life'):return 'K','visual symptom questionnaire'
 if has('peak velocity',s) and prior in 'HG':return ('H','imaging modality specified') if has('ultrasound|doppler|sonograph|echocardiogra|mri',s) else ('G','physical velocity without imaging evidence')
 if has(r'\b(agreement rate|interrater|interobserver|concordance|test.retest|measurement error|diagnostic accuracy)\b') or (has('comparison of|agreement') and has('mean error|limits of agreement|measurement bias',d)):return 'U','measurement validity'
 if has(r'\b(number|count|rate) of .* (per|/) *(patient|participant|subject)') and prior=='D':return 'U','event count per person'
 if has(r'\b(number|count) of .*\b(exams|scans|images|examinations)\b') and has('collection|dataset|database',d):return 'U','image collection size'
 if has(r'\b(ecg|ekg|eeg|emg|electrocardiogra\w*|electroencephalogra\w*|electromyogra\w*|action potential|evoked potential|nerve conduction)\b',s) and prior in 'GKL' and not has('blood pressure|heart rate|pain|symptoms|quality of life'):return 'F','electrophysiology'
 if has(r'\b(intima[ -]media thickness|ventricular wall thickness|coronary calcium score|echogenicity|echo density)\b',s) and prior=='G':return 'H','structural imaging measure'
 if has(r'\b(urinary recovery|urinary excretion|fraction excreted|renal clearance|drug clearance)\b') and has('pharmacokinetic|bioavailability|mass balance',context.casefold()):return 'O','drug disposition in PK trial'
 if has(r'\b(percentage|percent|%)') and has(r'body surface area|lesion count|tumou?r diameter|wound area|lesion area') and not has('score|index|participants|subjects|patients'):return 'G','physical extent'
 if has(r'\b(rejection|acute .* injury|infarction|new onset|incident cases|new diagnosis|delirium)\b') and has('diagnos|criteria|confusion assessment|banff|biopsy.confirmed',s) and not has('adverse|time to|severity|score'):return 'V','diagnosed clinical event'
 if prior=='D' and has('percentage of|proportion of') and has('progression|recurrence|metasta|relapse') and not has('survival|time to'):return 'B','progression proportion'
 if has('vigilance task|attention task|memory test|reaction time task|cognitive battery|executive function|psychomotor test'):return 'L','cognitive testing'
 if has(r'\b(alcohol|opioid|cocaine|tobacco|substance|nicotine) (use|dependence)|use of (alcohol|opioids|tobacco|cocaine)') and has('relapse|abstinence|dependence',s):return 'L','substance use behavior'
 if has(r'\b(workgroup|teamwork|organizational|staff engagement|safety culture|workplace)\b'):return 'U','organizational outcome'
 if prior in 'NLK' and has('symptom bother|symptom severity|symptom burden|symptom frequency|pain intensity|itch severity|insomnia severity',s) and not has('quality of life|psychosis|depression|anxiety',t):return 'K','specific symptom score'
 if prior in 'LK' and has(r'symptom',s) and has('impact on .*function|function.*quality of life|activities of daily living',d) and has('questionnaire|index|inventory',t):return 'N','multidomain patient impact'
 if has('control|activity',t) and has('item|survey|questionnaire',d) and has('symptom',d) and not has('physical activity|control group|placebo'):return 'J','multidomain disease control scale'
 if prior=='U' and has(r'\w+(ectomy|plasty|ostomy|otomy|scopy|centesis)\b') and not has('after|following|complication|time to|related|postoperative'):return 'T','procedure as endpoint'
 return prior,''
def key(x,source="",context="",log=None):
 def apply(pattern,replacement,s):
  out=re.sub(pattern,replacement,s)
  if log is not None and out!=s:log.add(pattern)
  return out
 s=canonical(x)
 evidence=source.casefold()
 if re.search(r"m[eé]ni[eè]re",context.casefold()) and re.search(r"\bdvds?\b",evidence):
  s=apply(r'^(?:number of )?dvds?(?: (?:at )?weeks? \d+(?: to \d+)?)?$','definitive vertigo days',s)
 if re.search(r"\b(?:bcva|best.corrected visual acuity)\b",evidence) and "letter" in evidence:
  s=apply(r"^(best corrected visual acuity loss) (?:>=|≥|at least) *[0-9]+ letters?(?: (?:treated|study) eye)?$",r"\1",s)
 for a,b in [('non fatal','nonfatal'),('cv death','cardiovascular death'),('mi','myocardial infarction'),('t1w','t1 weighted'),('t2w','t2 weighted'),('achievement','attainment'),('healthcare provider','provider'),('medical care visit','medical visit'),('due to','for'),('adhesions','adhesion'),('images','image'),('non saes','nonserious adverse event'),('cam icu','confusion assessment method for the icu'),('bayley iii','bayley scales of infant and toddler development third edition'),('awaken','waking')]:
  s=apply(r'\b'+a+r'\b',b,s)
 s=apply(r'\b(the|a) (?=same\b)','',s)
 s=apply(r'\b(\d+) point mace \(([^()]+)\)',lambda m:m[2] if len(re.split(r', | and | or ',m[2]))==int(m[1]) else m[0],s)
 s=apply(r'\bnonfatal myocardial infarction, (?=nonfatal stroke)','nonfatal myocardial infarction or ',s)
 s=apply(r'^acute brain dysfunction \((delirium)\) \(confusion assessment method for the icu\)$',r'\1 assessed by the confusion assessment method for the icu',s)
 s=apply(r'^volume of distribution \(vz/f\)$','apparent volume of distribution during the terminal phase',s)
 s=apply(r'\b(\w+) subscale composite score$',r'\1 composite score',s)
 s=apply(r' subscale score$',' subscale',s)
 s=apply(r' (pain|nausea|fatigue|dyspnea) symptoms$',r' \1',s)
 s=apply(r'^decline in (.+?)(?: function)?$',r'\1 decline',s)
 s=apply(r'^(reaction time|response time|completion time|accuracy) (?:of|on) (.+)$',r'\2 \1',s)
 s=apply(r'^number of (\w+) (?:on|in) (.+ (?:task|test))$',r'\2 total \1',s)
 s=apply(r'^(artifacts|findings) (.+ image)$',r'\2 \1',s)
 s=apply(r'^(depression)/(dejection) scale score$',r'\1 and \2 score',s)
 s=apply(r'^(.*scale) item for (.+)$',r'\1 \2 score',s)
 s=apply(r'^(.*) (visual analog scale|numeric rating scale) score$',r'\2 \1 score',s)
 if re.search(r'no pain.*(?:severe|worst|maximum) pain',evidence):s=apply(r'^(visual analog scale|numeric rating scale) pain intensity score$',r'\1 pain score',s)
 s=apply(r'^cumulative urine excretion of [a-z]+(?:ditan|mab|statin|tinib|gliflozin|sonide|cycline|prazole|gliptin|parin|vir|cillin) and metabolites$', 'cumulative urine excretion of drug and metabolites',s)
 s=apply(r'^treatment emergent serious adverse event and nonserious adverse event$', 'treatment emergent adverse event',s)
 return ' '.join(s.split())

import re
def resolve(source,previous,codes):
 s=source.lower()
 title=s.splitlines()[0]
 # Follow the reported endpoint unit. Avoid relabeling solely on mentions in the protocol.
 if re.search(r'\b(?:time to|duration of|time until|time from)\b',title) and not re.search(r'number of .* per (?:patient|subject|participant)',title):
  return codes['D'],'Elapsed time'
 if re.search(r'\b(?:dexa|dxa|densitometry|absorptiometry|mri|echocardiograph\w*|ultrasounds?)\b',s) and not re.search(r'\b(?:number of|count of)\b',title) and previous in [codes[x] for x in 'FGH']:
  return codes['H'],'Imaging-derived quantity'
 if re.search(r'\b(?:success rate|response rate|responder rate)\b',title) or (re.search(r'percentage of (?:participants|subjects|patients)',title) and re.search(r'\b(?:target|goal|response|success)\b',title)):
  return codes['A'],'Target or response proportion'
 if re.search(r'\brescue (?:medication|therapy|drug|inhaler)',title) and not re.search(r'\b(?:time|delay|adherence|compliance|without)\b',title):
  return codes['T'],'Rescue resource use'
 if previous==codes['N'] and re.search(r'\b(?:pain|fatigue|symptom bother|sleep disturbance|insomnia severity|nausea|itching|dyspnea)\b',title) and not re.search('quality of life|health status',title):
  return codes['K'],'Specific symptom burden'
 if previous==codes['D'] and re.search(r'\b(?:implant|graft|device|prosthesis)\b',title) and not re.search('time to|duration|kaplan|hazard|survival analysis',s) and re.search('still in place|loss at|status at|present at',s):
  return codes['U'],'Fixed-time status'
 return previous,''

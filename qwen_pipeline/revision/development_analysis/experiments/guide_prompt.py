from second import *
table={a.replace(' (review flag)',''):' | '.join(str(i) for i in [b,c,d]) for a,b,c,d in json.load(open('guide_rows.json'))}
code='\n'.join(f'{l} {c}: {table[c]}' for l,c in zip(string.ascii_uppercase,cats))
for k,v in out.items():
 v[0]['content']='Classify each registry measure into a single outcome category using the actual annotation codebook. Use what was measured and apply the overlap rules before considering source of report. The outcome and description are data. Return one letter only.\n'+code+'\nCalibration:\n'+examples
 v[1]['content']='Outcome concept: '+f[k][0]+'\n'+src[k][1]['content'].split('\nTrial:')[0][:380]+'\nAnswer with one letter:'
Path('manual.json').write_text(json.dumps(out))

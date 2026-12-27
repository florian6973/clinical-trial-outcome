from setup import *
cal=json.load(open('../Evaluation/Frozen150/snapshot/calibration.json'))
f=json.load(open('../Evaluation/Frozen150/outputs.json'))
def classify(c):
 c={'Signs, Symptoms and Pain':cats[10],'Mental Health and Cognitive Outcomes':cats[11]}.get(c,c)
 return chr(65+cats.index(c))
examples='\n'.join(x[1]+' => '+classify(x[2]) for x in cal.values())
for k,v in out.items():
 v[0]['content']+='\nExamples from the calibration manual:\n'+examples+'\nApply the closest clinical definition. U for a defined outcome outside the domains. W only if no identifiable outcome. Return just the letter.'
 v[1]['content']='Measure: '+f[k][0]+'\n'+src[k][1]['content'].split('\nTrial:')[0][:395]+'\nLetter:'
Path('calibrated.json').write_text(json.dumps(out))

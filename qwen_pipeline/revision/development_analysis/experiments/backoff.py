import zipfile,io,csv,json,collections
def norm(x):return ' '.join(x.lower().split())
with zipfile.ZipFile('cometa.zip') as z:
 train=list(csv.DictReader(io.TextIOWrapper(z.open('cometa/splits/stratified_general/train.csv'),encoding='utf8'),delimiter='\t'))
lookup=collections.defaultdict(collections.Counter)
for r in train:lookup[norm(r['Term'])][r['General SNOMED ID']]+=1
lookup={t:cnt.most_common(1)[0][0] for t,cnt in lookup.items()}
json.dump(lookup,open('trainlookup.json','w'))
for task in ['cometa','liu']:
 a=json.load(open(task+'.json'));v=set(json.load(open('disorders.json')))
 for b in [a,[x for x in a if x[1] in v]]:
  print(task,len(b),sum(norm(t[0]) in lookup for t in b),sum(lookup.get(norm(t[0]))==t[1] for t in b))

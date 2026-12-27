import csv,json,collections
rows=list(csv.DictReader(open('stratified_general.csv'),delimiter='\t'))
v=set()
for l in open('terms.txt'):
 if l.strip().endswith(' (disorder)'):v.add(l.split('||')[0])
r=[[x['Term'],x['General SNOMED ID']] for x in rows]
print(len(r),len(set(x[0] for x in r)),sum(x[1] in v for x in r),len(set(x[0] for x in r if x[1] in v)))
print(collections.Counter(x[1] for x in r).most_common(3))
json.dump(r,open('cometa.json','w'));json.dump(sorted(v),open('disorders.json','w'))

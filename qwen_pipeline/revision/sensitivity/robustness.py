"""Deterministic bounds on trial prevalence using only published aggregate counts."""
import csv,collections
from pathlib import Path
root=Path(__file__).parent
def read(f):return list(csv.DictReader((root/f).open(encoding='utf-8-sig')))
areas=collections.defaultdict(dict)
phase={}
for r in read('domain.csv'):
 areas[r['area']][r['category']]=int(r['trial n']),int(r['trials'])
for r in read('phase.csv'):
 phase[r['phase'],r['outcome_category']]=int(r['n_trials']),int(r['total_trials_in_phase'])
assert len(areas)==24 and sum(int(r['pair n']) for r in read('domain.csv'))==561609
safety='Adverse Events/Safety'
def pct(x):return 100*x[0]/x[1]
def gap(x,y,b=0):return max(0,pct(x)-b)-min(100,pct(y)+b)
def line(group,k,x,l,y):
 d=gap(x,y)
 return [group,k,*x,l,*y,round(d,4),round(d/2,4)]+[round(gap(x,y,b),4) for b in budgets]
budgets=[1,2,5,10,20]
rows=[]
for name,v in areas.items():
 assert len({n for _,n in v.values()})==1
 k,l=sorted(v,key=lambda a:pct(v[a]),reverse=True)[:2]
 rows.append(line(name,k,v[k],l,v[l]))
for b in budgets:
 print(b,sum(r[9+budgets.index(b)]>0 for r in rows),sum(r[1]==safety and r[7]>2*b for r in rows),sum(max(map(pct,v.values()))-pct(v[safety])<=2*b for v in areas.values()))
for cat in sorted(set(k for p,k in phase)):
 x,y=phase['Phase 1',cat],phase['Phase 3',cat]
 if pct(x)<pct(y):x,y=y,x;first,last='Phase 3','Phase 1'
 else:first,last='Phase 1','Phase 3'
 rows.append(line(cat,first,x,last,y))
assert len(rows)==45
with (root/'bounds.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['area_or_category','higher','n1','N1','lower','n2','N2','gap_pp','tie_bound_pp']+[f'min_gap_at_{b}pp' for b in budgets]);w.writerows(rows)
with (root/'summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['bound_pp','stable_area_leaders','stable_phase_directions','minimum_safety_leaders','maximum_possible_safety_leaders'])
 for b in budgets:
  stable=sum(gap(v[k],v[l],b)>0 for v in areas.values() for k,l in [sorted(v,key=lambda a:pct(v[a]),reverse=True)[:2]])
  phase_stable=sum(abs(pct(phase['Phase 1',k])-pct(phase['Phase 3',k]))>2*b for p,k in phase if p=='Phase 1')
  w.writerow([b,stable,phase_stable,sum(pct(v[safety])-max(pct(z) for k,z in v.items() if k!=safety)>2*b for v in areas.values()),sum(max(map(pct,v.values()))-pct(v[safety])<=2*b for v in areas.values())])

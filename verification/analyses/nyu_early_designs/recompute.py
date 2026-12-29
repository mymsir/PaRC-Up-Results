"""Recompute the scores of the 18 earlier NYU runs from confusion counts. The tables in data/ are checked. Nothing is written."""
import csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent/'data'
counts=np.load(root/'early_counts.npz',allow_pickle=False)
def rows(f):
 with (root/(f+'.csv')).open(encoding='utf-8') as src:return list(csv.DictReader(src))
def miou(k):
 x=counts[k].astype('int64'); t=x.diagonal(axis1=-2,axis2=-1);u=x.sum(-1)+x.sum(-2)-t
 assert x.shape[-2:]==(40,40) and x.min()>=0
 assert np.all(x.sum(axis=(-1,-2))==(166538271 if k.startswith('test_') else 40652968))
 return 100*np.divide(t,u,out=np.zeros_like(t,dtype=float),where=u>0).mean(-1)
def eq(a,b): np.testing.assert_allclose(a,np.asarray(b,dtype=float),rtol=0,atol=1e-8)
trials=rows('early_fits18');curves=rows('early_dev600');fixed=rows('early_frozen');d={}
assert (len(trials),len(curves),len(fixed))==(18,600,7)
for r in trials:
 m,s=r['method'],r['seed']
 if r['test_mIoU40_pct']:
  eq(miou('test_'+m+'_'+s),r['test_mIoU40_pct'])
 else:
  a=d[m,s]=miou('dev_'+m.replace(' ','_')+'_'+s)
  eq(a,[q['miou40_pct'] for q in curves if (q['method'],q['seed'])==(m,s)])
  eq((a.argmax()+1)*500,r['best_at'])
  for k,val in [('best',a.max()),('last',a[-1]),('tail10',a[-10:].mean())]:eq(val,r[k+'_mIoU40_pct'])
for r in rows('early_matched'):
 a,b=[d[r[k],r['seed']] for k in ('left','right')]
 for k,val in [('best_gap_pp',a.max()-b.max()),('last_gap_pp',a[-1]-b[-1]),('tail10_gap_pp',(a-b)[-10:].mean()),('at_left_best_pp',(a-b)[a.argmax()]),('at_right_best_pp',(a-b)[b.argmax()]),('positive_of_50',(a>b).sum()),('matched_mean_pp',(a-b).mean())]:eq(val,r[k])
for r in fixed:
 k='fixed_'+r['model']+'_'+r['seed']+'_'
 a,b=k+'native',k+r['condition']
 eq(miou(a),r['native_mIoU40_pct']);eq(miou(b),r['intervened_mIoU40_pct'])
 eq(miou(b)-miou(a),r['delta_pp'])
 eq(np.trace(counts[b])-np.trace(counts[a]),int(r['repair'])-int(r['damage']))
 eq(100*int(r['changed_pixels'])/int(r['valid_pixels']),r['changed_pct'])
print('Verified mIoU: 600 development windows, 6 fixed test runs, 7 frozen contrasts.')

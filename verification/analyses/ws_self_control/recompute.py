"""Recompute the comparisons with Self, and with one part of the traversal left out, from counts for 20 parts and archived omitted-part scores for 5 and 10 parts.
The tables in data/ are checked against the counts. Nothing is written."""
import json, io, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
DATA = Path(__file__).resolve().parent / 'data'
read=lambda n:(DATA/n).read_bytes()
digest=lambda b:hashlib.sha256(b).hexdigest()
man=json.loads(read("manifest.json"))
assert man['verified_seeds']==[43,44] and man['state']=='COMPLETE'
for name,h in man["content_sha256"].items(): assert digest(read(name))==h
def csv(n):return pd.read_csv(io.BytesIO(read(n+'.csv')))
def npz(n):return np.load(io.BytesIO(read(n+'.npz')),allow_pickle=False)
t=csv('summary').set_index(['method','seed'])
c=csv('curves').set_index(['method','seed','epoch']).sort_index()
pairs=csv('paired_pp').set_index(['contrast','seed'])
cl=csv('class_deltas').set_index(['seed','rule','label']).sort_index()
lso=csv('leave_segment_out')
seg=npz('segment_counts')
counts=npz('counts')
cols=['Best17','Last17','Tail17','Sel15','Last15','Tail15']
m='CTRL-DyLocal';f='PaRC-Up-Self'
seeds=[43,44]
rawnames=man['raw_labels'];names=man['mapped_labels']
def check(a,b):np.testing.assert_allclose(a,b,atol=2e-9,rtol=0)
def per(a):
    diag=np.diagonal(a,axis1=-2,axis2=-1)
    denom=a.sum(-1)+a.sum(-2)[...,:a.shape[-2]]-diag
    return 100.0*diag/np.maximum(denom,1)
def remap(raw):
    out=np.zeros((len(raw),15,16),dtype=np.int64)
    for i,g in enumerate(man['mapping']):
        if g==15:continue
        for j,h in enumerate(man['mapping']):out[:,g,h]+=raw[:,i,j]
    return out
res={};full={};selected={};r17={};per15={}
for s in seeds:
    rec=json.loads(read('receipts/%s_s%d.json'%(f,s)))
    assert (rec['epochs'],rec['attempts'],rec['state'],rec['parameters'],rec['official_test_calls'])==(80,74640,'complete',26554754,0)
    assert sum(c.loc[(f,s)]['skips'])==rec['skips']
    assert rec['ctrl_matching_fields']['model']['parameters']==rec['parameters']
    gt=np.array(rec['ctrl_matching_fields']['gt'])
    assert (gt>0).sum()==17
    for method in [m,f,'A0','A1','A2','A2-self']:
        k=method,s
        raw=counts['%s_s%d'%k]
        assert raw.shape==(80,18,18) and (raw>=0).all() and (raw.sum(-1)==gt).all()
        mapped=remap(raw)
        r17[k]=per(raw)[:,gt>0]
        per15[k]=per(mapped)
        cv=full[k]=np.array([r17[k].mean(-1),per15[k].mean(-1)])
        check(cv.T,c.loc[k][['mIoU17_pct','mIoU15_pct']].values)
        b=selected[k]=np.argmax(cv[0])
        assert b+1==t.loc[k].best17_epoch
        res[k]=np.stack([cv[:,b],cv[:,-1],cv[:,-10:].mean(1)],axis=1).ravel()
        check(res[k],t.loc[k,cols].values.astype(float))
        if method in (m,f):
            for tag,i in [('best',b),('last',79)]:
                for n in [20]:
                    a=seg['%s_s%d_%s_%d'%(method,s,tag,n)]
                    check(a.sum(0),mapped[i])
    dyn=res[m,s]-res[f,s];bil=res['A2',s]-res['A2-self',s]
    for name,row in [('PaRC-Self',dyn),('A2-A2self',bil),('SourceInteraction',dyn-bil),('PaRC-A1',res[m,s]-res['A1',s]),('Self-A1',res[f,s]-res['A1',s])]:
        check(row,pairs.loc[(name,str(s)),cols].values)
    for rule,ix in [('Sel15',None),('Last15',-1),('Tail15',slice(-10,None))]:
        def v(md):return per15[md,s][selected[md,s] if ix is None else ix].reshape((-1,15)).mean(0)
        check(v(m)-v(f),cl.loc[(s,rule),'PaRC_minus_Self_pp'].reindex(names).values)
for (s,ru,n),g in lso.groupby(['seed','rule','n_segments']):
    def scores(md):
        if n in (5,10):
            key='%s_s%d_%s_%d'%(md,s,'best' if ru=='Sel15' else 'last',n)
            saved=csv('segment_counts')
            rows=saved[saved.key==key].sort_values('omitted_part')
            assert len(rows)==n
            return rows.miou_pct.to_numpy()
        a=seg['%s_s%d_%s_%d'%(md,s,'best' if ru=='Sel15' else 'last',n)]
        return per(a.sum(0)-a).mean(-1)
    check(scores(m)-scores(f),g.sort_values('omitted_1based').PaRC_minus_Self_pp.values)
d=np.stack([full[m,s]-full[f,s] for s in seeds])
bd=np.stack([full['A2',s]-full['A2-self',s] for s in seeds])
cd=cl.PaRC_minus_Self_pp.unstack('seed')
cvmean=cd.mean(axis=1).unstack('rule')[['Sel15','Last15','Tail15']]
ls=lso.groupby(['rule','n_segments','omitted_1based'])['PaRC_minus_Self_pp'].mean().reset_index()
if __name__=='__main__':
    print('Recomputed 960 epochs, 140 leave-block-out contrasts, all agree.')
    print(t.groupby(level=0)[cols+['BF1_legacy_selected_pct']].mean().round(6).to_string())
    print('Classes');print(cvmean.round(4));print(cd.loc['Tail15'].round(4))
    for k in cvmean:
        print(k,'positive',sum(cvmean[k]>0),'both', (cd.loc[k].min(axis=1)>0).sum(),'drop biggest positive class',cvmean[k].nsmallest(14).mean())
    for table,keys in [(lso,['rule','seed','n_segments']),(ls,['rule','n_segments'])]:
        print(table.groupby(keys).PaRC_minus_Self_pp.agg(['min','max',lambda x:sum(x>0)]))
    for j,s in enumerate(seeds):
        a=d[j,1]
        print(s,'15 gap over 80', a.min(),a.max(),np.where(a<=0)[0][-1]+1, 'positive count per decade', (a.reshape(8,10)>0).sum(1),'block mean',a.reshape(8,10).mean(1))
        print('tail range',a[-10:].min(), a[-10:].max(), 'interaction tail', (a-bd[j,1])[-10:])
        print('BF1/PA gaps (selected, last, tail) and time')
        for method in [m,f]:
            b=selected[method,s]
            rows=c.loc[method,s]
            print(method,rows.epoch_seconds.sum()/3600,rows[['BF1_legacy_pct','PA_legacy_pct']].iloc[[b,-1]].values,rows[['BF1_legacy_pct','PA_legacy_pct']].tail(10).mean().values)
        print('17 selected vehicle contrib', (r17[m,s][selected[m,s],11]-r17[f,s][selected[f,s],11])/17)
    print('mean diff, last 5/10/15/20/30/40')
    for n in [5,10,15,20,30,40]:print(n,d[:,1,-n:].mean(1), (d-bd)[:,1,-n:].mean(1))
    print('per seed per class Sel15\n',cd.loc['Sel15'])

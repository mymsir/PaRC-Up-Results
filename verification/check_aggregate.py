"""Offline audit of aggregate PaRC-Up results. No inference or frame inputs."""
from pathlib import Path
import csv
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
A=ROOT/'analyses'
D=ROOT/'pooled'
ORDER='ws_decoder_counts ws_self_control ws_contrasts ws_design_tables ws_early_studies ws_probes ws_class_paths timing nyu_early_designs'.split()
if not __debug__:
    raise SystemExit('Enable assertions and rerun without -O')

def manifest():
    with (ROOT/'inventory.csv').open(encoding='utf-8',newline='') as fp:
        expected={r['file']:(int(r['bytes']),r['sha256']) for r in csv.DictReader(fp)}
    actual={p.relative_to(ROOT).as_posix():(p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())
            for p in ROOT.rglob('*') if p.is_file() and p!=ROOT/'inventory.csv' and '__pycache__' not in p.parts}
    assert expected==actual, 'Files missing, modified or added'
    print('Inventory checked:',len(actual),'files plus inventory.csv')

def original():
    n=cells=0
    with tempfile.TemporaryDirectory() as t:
        q=Path(t)/'analyses'
        shutil.copytree(A,q,ignore=shutil.ignore_patterns('results','__pycache__'))
        for name in ORDER:
            c=q/name
            check=subprocess.run([sys.executable,'-B','recompute.py'],cwd=c,capture_output=True,
                     env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1'))
            if check.returncode:
                raise RuntimeError(name+' '+check.stderr.decode(errors='replace')[-1400:])
            out=sorted(f.name for f in (c/'results').glob('*.csv'))
            assert out==sorted(f.name for f in (A/name/'results').glob('*.csv')),name
            for filename in out:
                n+=1
                with (c/'results'/filename).open(encoding='utf-8-sig',newline='') as f, (A/name/'results'/filename).open(encoding='utf-8-sig',newline='') as g:
                    for i,(a,b) in enumerate(zip(csv.reader(f),csv.reader(g),strict=True)):
                        for x,y in zip(a,b,strict=True):
                            cells+=1
                            assert x==y or (i>0 and math.isclose(float(x),float(y),abs_tol=2e-9,rel_tol=0)), (name,filename,i)
            print(name, 'recomputed CSVs:',len(out)) if out else print(name,'internal tests passed')
    print('Modules including adapted Self:',len(ORDER),'regenerated CSVs:',n,'cells including headers:',cells)

def eq(x,y):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),rtol=0,atol=2e-9)

def segments():
    z=np.load(D/'ws_segments.npz',allow_pickle=False)
    mious=pd.read_csv(D/'ws_segments.csv')
    assert all(k.endswith('_20') for k in z.files)
    tab=pd.read_csv(D/'ws_omitted.csv')
    def scores(model,seed,parts):
        if parts in (5,10):
            rows=mious[mious.key==f'{model}_s{seed}_{parts}'].sort_values('omitted_part')
            assert len(rows)==parts
            return rows.miou_pct.to_numpy()
        a=z[f'{model}_s{seed}_{parts}'].astype('int64')
        c=a.sum(0)-a
        truth=c.sum(-1)
        tp=c[:,:,:15].diagonal(axis1=1,axis2=2)
        union=truth+c.sum(-2)[:,:15]-tp
        return np.array([100*(t[g>0]/u[g>0]).mean() for g,t,u in zip(truth,tp,union)])
    for m,tag in [('A1','PaRC-A1'),('PaRC-Up-Self','PaRC-Self')]:
        vals=[]
        for k in [5,10,20]:
            r=tab[(tab.contrast==tag)&(tab.partitions==k)].sort_values('omitted_part')
            assert len(r)==k
            v=np.stack([scores('CTRL-DyLocal',s,k)-scores(m,s,k) for s in [43,44]])
            for arr,field in zip([*v,v.mean(0)],['seed43_pp','seed44_pp','mean_pp']):
                np.testing.assert_allclose(arr,r[field],rtol=0,atol=1e-6)
            vals.extend(v.mean(0))
        print('WS Sel15',tag,'positive',sum(x>0 for x in vals),'/ 35, range (pp)',round(min(vals),5),round(max(vals),5))

def fixed():
    z=np.load(D/'nyu_pooled.npz',allow_pickle=False)
    def score(t,p,g):
        u=p+g-t
        return 100*np.divide(t,u,out=np.zeros_like(t,dtype=float),where=u>0)
    def s(prefix):
        return score(z[prefix+'_tp'],z[prefix+'_pred'],z['truth'])
    src=s('source')
    a,b,c,y=s('factor').mean(-1)
    eq(src[0,:2].mean(-1),y)
    perclass=src[0]-src[1]
    keep=np.argsort(-perclass.mean(0))[2:]
    effects=dict(PaRC_minus_Self=perclass.mean(1),PaRC_minus_Self_seeds43_44=perclass[:2].mean(1),
                 PaRC_minus_Self_38_posthoc=perclass[:,keep].mean(1),PaRC_minus_A0=y-a,PaRC_minus_A1=y-b,
                 PaRC_minus_A2=y-c,A2_minus_A0=c-a,branch_interaction=(y-b)-(c-a))
    ref=pd.read_csv(D/'fixed795_contrasts.csv').set_index('contrast')
    assert set(ref.index)==set(effects)
    for key,x in effects.items():
        eq([*x,x.mean()],ref.loc[key].iloc[:4].dropna())
        print('NYU Fixed795',key,'seeds',len(x),'pp',round(x.mean(),7))
    cm=z['endpoints']
    v=score(cm.diagonal(axis1=-1,axis2=-2),cm.sum(-2),cm.sum(-1)).mean(-1)
    r=pd.read_csv(D/'endpoints.csv').set_index('measure')
    for key,x in zip(['Fixed635_PaRC','Fixed635_Self','BestDev635_PaRC_last','Fixed635_PaRC_minus_Self','PaRC_BestDev635_last_minus_Fixed635'],[*v.T,v[:,0]-v[:,1],v[:,2]-v[:,0]]):
        eq([*x,x.mean()],r.loc[key,['s43','s44','mean']])
    print('NYU Fixed635 PaRC-Up minus Self pp',round((v[:,0]-v[:,1]).mean(),7))

def development():
    curves=pd.read_csv(D/'bestdev900.csv')
    fits={}
    for k,t in curves.groupby(['model','seed']):
        assert len(t)==50 and t.attempt.is_unique
        w=t.sort_values('attempt')
        x=w.dev_mIoU40_pct.to_numpy()
        fits[k]=np.array([x.max(),x[-1],x[-10:].mean(),w.dev_BF1_pct.to_numpy()[x.argmax()],x.mean()])
    assert len(fits)==18
    for s in [43,44]:
        fits['A1_balanced',s]=(fits['A1',s]+fits['A1_repeat',s])/2
    ref=pd.read_csv(D/'bestdev_contrasts.csv',dtype={'seed':str})
    for (m,b),r in ref.groupby(['method','baseline']):
        v=np.stack([fits[m,s]-fits[b,s] for s in (43,44)])
        eq(np.vstack((v,v.mean(0))),r.set_index('seed').loc[['43','44','mean']].iloc[:,2:])
        print('BestDev635',m,'minus',b,'best, last, tail10 pp',np.round(v.mean(0)[:3],6))
    print('18 fits, 900 development evaluations, two seeds. Balanced A1 is a sensitivity analysis.')

def mechanism():
    z=np.load(D/'nyu_mechanism.npz',allow_pickle=False)
    pairs=100*(z['correct'][:,:,:2]-z['correct'][:,:,2:])/z['valid']
    pairs=pairs[...,0]-pairs[...,1]
    eq(pairs.ravel(),pd.read_csv(D/'fixed635_pairs.csv').C_pp)
    raw,inp,res=pairs.mean((1,2))
    eq([raw,inp,res,inp-raw,res-inp,100*(1-abs(res/inp))],pd.read_csv(D/'fixed635_matching.csv').estimate)
    print('Fixed635 C raw/input/residual (pp)',np.round([raw,inp,res],8))
    t=z['transition'].astype(float)
    modes=z['transition_modes'].tolist()
    den=t[0,0].sum(-1)
    results={}
    for tag,src,coef in [('delete_H_minus_delete_U',['no_H','no_U'],[1,-1]),
            ('delete_both_minus_sum_of_single_deletions',['no_Local','no_H','no_U','normal'],[1,-1,-1,1]),
            ('shuffle_H_minus_shuffle_U',['H_shuffle','U_shuffle'],[1,-1]),
            ('historical_P1_circular_shift_H_minus_U',['H_shift_pos','H_shift_neg','U_shift_pos','U_shift_neg'],[.5,.5,-.5,-.5])]:
        v=np.einsum('knbd,n->kbd',t[:,[modes.index(k) for k in src]],coef)
        for metric,x in [('damage_pp',v[...,2]),('repair_pp',v[...,1]),('PA_pp',v[...,1]-v[...,2]),('correctness_switches_pp',v[...,1]+v[...,2])]:
            for seed,u in zip(('43','44','paired'),[*x,x.mean(0)]):
                y=100*u/den
                for band,val in zip(['0-2','3-5','6+','near_minus_interior'],[*y,y[0]-y[2]]):
                    results[tag,metric,seed,band]=val
    ref=pd.read_csv(D/'p1_transitions.csv')
    assert len(ref)==len(results)==192
    for r in ref.itertuples():
        eq(results[r.contrast,r.metric,r.seed,r.band],r.value)
    modes=z['modes'].tolist()
    ref=pd.read_csv(D/'m1_means.csv')
    for r in ref.itertuples():
        v=[]
        for source in 'HU':
            indices=[modes.index(r.rule+'_'+tag+'_'+source) for tag in (['pp','mm'] if r.diagonal=='A' else ['pm','mp'])]
            f=100*z['flips'][:,indices].mean((0,1))/z['gt']
            loss=100*(z['tp'][:,0:1]-z['tp'][:,indices]).mean((0,1))/z['gt']
            v.append((f,loss,100*loss/f))
        (fh,lh,kh),(fu,lu,ku)=v
        delta=kh-ku
        eq([fh[0],fu[0],kh[0],ku[0],*delta,delta[0]-delta[2],(lu-lh)[0],(lu-lh)[2],(lu-lh)[0]-(lu-lh)[2]],r[3:])
    print('P1 point estimates:',len(results),'M1 and calibration rows:',len(ref))

if __name__=='__main__':
    manifest()
    original()
    segments()
    fixed()
    development()
    mechanism()
    from check_frozen import run
    run()
    print('Aggregate checks passed. Archived bootstrap bounds were not recomputed.')

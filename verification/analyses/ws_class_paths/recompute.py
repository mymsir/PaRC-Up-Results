"""Recompute class contributions, the comparison with the zero-mean control and the cost of removing the offsets."""
from pathlib import Path
import argparse
import csv
import math
import numpy as np

SEEDS = (43, 44)
LABELS = ('asphalt dirt mud water gravel other-terrain tree-trunk tree-foliage '
          'bush fence structure pole vehicle rock log other-object sky grass').split()
KEPT = [x for x in LABELS if x not in {'vehicle', 'asphalt', 'pole'}]
ALIASES = {'AB-A':'AB-A-Local', 'AB-B':'AB-B-BlockMean', 'PaRC-Up':'CTRL-DyLocal',
           'Mass':'P1-Mass', 'A1':'A1'}
RAW = 'ws_decoder_counts/data/counts_18_classes.npz'
MAPPED = 'ws_decoder_counts/data/counts_15_classes.npz'
NATIVE = 'ws_probes/data/offset_probe.csv'
PAIRED = 'ws_probes/data/offset_probe_paired.csv'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_rows(filename):
    with filename.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({key: (f'{v:.10f}' if isinstance(v, (float, np.floating)) else v)
                        for key, v in row.items()})


def compute_metrics(root):
    # Merge both axes of each confusion table. Only the GT vehicle row is discarded.
    M = np.zeros((18, 16), dtype=np.int64)
    for i, label in enumerate(LABELS):
        dst = {'asphalt':'other-terrain', 'pole':'other-object'}.get(label, label)
        M[i, (KEPT + ['vehicle']).index(dst)] = 1
    scores, selections, selected_rows = {}, {}, []
    reference = None
    with np.load(root / RAW, allow_pickle=False) as raw, np.load(root / MAPPED, allow_pickle=False) as mapped:
        for model, alias in ALIASES.items():
            for seed in SEEDS:
                ident = f'{alias}_s{seed}'
                A = raw[ident]
                n = 71 if (model, seed) == ('AB-B', 43) else 80
                check(A.shape == (n, 18, 18) and A.dtype.kind in 'iu' and np.min(A) >= 0, ident)
                A = A.astype(np.int64)
                if reference is None:
                    reference = A[0].sum(axis=1)
                check((A.sum(axis=-1) == reference).all(), 'GT support changed: '+ident)
                mask = reference > 0
                check(mask.sum() == 17, ident)
                d = A.diagonal(axis1=1, axis2=2)
                i17 = (100 * d[:,mask] / (A.sum(axis=2) + A.sum(axis=1) - d)[:,mask]).mean(axis=1)
                B = M[:, :15].T @ A @ M
                check(np.array_equal(B, mapped[ident]), '15-class count mismatch: '+ident)
                d = B.diagonal(axis1=1, axis2=2)
                check((B.sum(axis=2) > 0).all(), ident)
                cls = 100 * d / (B.sum(axis=2) + B.sum(axis=1)[:,:15] - d)
                scores[model, seed] = cls.mean(axis=1)
                if model != 'AB-B':
                    best = int(i17.argmax())
                    selections[model,seed] = cls[best]
                    selected_rows.append(dict(array=ident, model=model, seed=seed, epoch=best+1,
                        Best17_pct=i17[best], Sel15_pct=scores[model, seed][best], source=RAW))
    return scores, selections, selected_rows


def matched(scores):
    rows = []
    for start, end in [(1,71), (62,71)]:
        vals = []
        for seed in SEEDS:
            left = scores['AB-A', seed][start-1:end]
            right = scores['AB-B', seed][start-1:end]
            diff = left - right
            vals.append(diff)
        x,y=vals
        rows.append(dict(contrast='AB-A minus AB-B', metric='mIoU15', first_epoch=start, last_epoch=end,
                         paired_per_seed=len(x), s43_pp=x.mean(), s44_pp=y.mean(),
                         equal_seed_mean_pp=(x.mean()+y.mean())/2,
                         wins43=int((x>0).sum()), wins44=int((y>0).sum()),
                         ties43=int((x==0).sum()), ties44=int((y==0).sum()), source=RAW))
    return rows


def class_checks(selections):
    detail, summary, deltas = [], [], {}
    for key, left, right in [('dynamic','PaRC-Up','A1'), ('blend','AB-A','Mass')]:
        D = np.stack([selections[left,s] - selections[right,s] for s in SEEDS])
        deltas[key] = D
        means = D.mean(axis=0)
        rank = np.argsort(-means, kind='stable')
        check(means[rank[1]] > 0, 'Fewer than two positive classes')
        summary.append(dict(path=key, left=left, right=right, mean15_pp=means.mean(),
                    largest=KEPT[rank[0]], second=KEPT[rank[1]],
                    largest_pp=means[rank[0]], second_pp=means[rank[1]],
                    remaining13_s43_pp=D[0,rank[2:]].mean(), remaining13_s44_pp=D[1,rank[2:]].mean(),
                    remaining13_mean_pp=means[rank[2:]].mean(), source=RAW))
    for i, name in enumerate(KEPT):
        x, y = deltas['dynamic'][:,i], deltas['blend'][:,i]
        both = np.concatenate([x, y])
        direct = 'all_positive' if np.all(both>0) else 'all_negative' if np.all(both<0) else 'mixed_or_zero'
        detail.append(dict(category=name, PaRC_minus_A1_s43_pp=x[0], PaRC_minus_A1_s44_pp=x[1],
                    ABA_minus_Mass_s43_pp=y[0], ABA_minus_Mass_s44_pp=y[1], joint_direction=direct,
                    omitted_dynamic=int(name in (summary[0]['largest'],summary[0]['second'])),
                    omitted_blend=int(name in (summary[1]['largest'],summary[1]['second']))))
    return detail, summary


def offset(root):
    original = load_rows(root / NATIVE)
    pairs = load_rows(root / PAIRED)
    keys = {(str(s),e) for s in SEEDS for e in ['best','last']}
    idx = {(r['seed'],r['endpoint'],r['condition']):r for r in original}
    check(len(pairs)==4 and {(r['seed'],r['endpoint']) for r in pairs}==keys,
          'Missing or duplicated offset pairs')
    check(len(original)==len(idx)==8 and set(idx)=={(*k,c) for k in keys for c in ['native','zero']},
          'Expected native and zero conditions for each offset pair')
    counts = ['valid_pixels','changed','damage','repair','both_wrong_changed',
              'boundary4_net_added_errors','interior_net_added_errors']
    rows=[]
    for r in pairs:
        s,e=r['seed'],r['endpoint']
        n,z=idx[s,e,'native'],idx[s,e,'zero']
        check(r['difference']=='zero_minus_native' and n['checkpoint_epoch']==z['checkpoint_epoch']
              and int(n['images'])==int(z['images'])==64, 'Offset checkpoint mismatch')
        c={k:int(r[k]) for k in counts}
        a=dict(seed=s,endpoint=e,epoch=n['checkpoint_epoch'],images_per_fit=64)
        for var,field,delta in [('mIoU17','fixed17_panel_miou_percent','fixed17_panel_delta_pp'),
                                ('PA','PA_percent','PA_delta_pp')]:
            a[var+'_native_pct']=float(n[field])
            a[var+'_zero_pct']=float(z[field])
            a[var+'_zero_minus_native_pp']=float(r[delta])
            check(math.isclose(float(z[field])-float(n[field]),float(r[delta]),abs_tol=1e-8),delta)
        check(math.isclose(100*(c['repair']-c['damage'])/c['valid_pixels'],float(r['PA_delta_pp']),
                            abs_tol=1e-8),'Invalid PA contrast')
        rows.append(dict(**a, **c))
    combined = dict.fromkeys(rows[0], '')
    combined.update(seed='43 and 44',endpoint='pooled_counts')
    combined.update({k:sum(r[k] for r in rows) for k in counts})
    rows.append(combined)
    for a in rows:
        C, V=a['changed'],a['valid_pixels']
        check(0<C<=V and a['damage']+a['repair']+a['both_wrong_changed']==C, 'Invalid flip totals')
        net=a['damage']-a['repair']
        check(net==a['boundary4_net_added_errors']+a['interior_net_added_errors'], 'Invalid region totals')
        a.update(net_added_errors=net, flip_pct=100*C/V, damage_pct_of_flips=100*a['damage']/C,
                 repair_pct_of_flips=100*a['repair']/C, wrong_to_wrong_pct_of_flips=100*a['both_wrong_changed']/C,
                 K_per_100_flips=100*net/C, net_errors_pct_of_valid=100*net/V,
                 score_source=NATIVE, count_source=PAIRED)
    return rows,original,pairs


def rebuild(root, out):
    for path in (RAW,MAPPED,NATIVE,PAIRED):
        check((root/path).is_file(), f'Missing {path}')
    metrics,selected,checkpoints=compute_metrics(root)
    windows=matched(metrics)
    detail,summary=class_checks(selected)
    off,native,pairs=offset(root)
    positives=[r['category'] for r in detail if r['joint_direction']=='all_positive']
    negatives=[r['category'] for r in detail if r['joint_direction']=='all_negative']
    check(set(positives)=={'dirt','grass','gravel','rock'} and negatives==['bush'], 'Unexpected class signs')
    check(off[-1]['changed']==733047 and off[-1]['net_added_errors']==68046, 'Unexpected totals')
    check([(r['wins43'],r['wins44']) for r in windows]==[(54,53),(10,10)], 'Unexpected AB counts')
    check([round(r['remaining13_mean_pp'],4) for r in summary]==[0.0329,-0.5088], 'Unexpected omissions')
    out.mkdir(parents=True,exist_ok=True)
    files={'blend_windows':windows, 'selected_epochs':checkpoints,
           'class_paths':detail,'class_omissions':summary,'offset_costs':off,
           }
    for key,rows in files.items():
        save(out/(key+'.csv'),rows)
    print('AB mean differences (pp)', [round(float(r['equal_seed_mean_pp']),6) for r in windows])
    print('Jointly higher', positives, 'Jointly lower', negatives)
    print('Mean over the remaining 13 classes (pp)', [round(float(r['remaining13_mean_pp']),6) for r in summary])
    print('Offset flips, net errors, net per 100', off[-1]['changed'], off[-1]['net_added_errors'],
          round(off[-1]['K_per_100_flips'],6))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    p.add_argument('--out',type=Path,default=here/'results')
    rebuild(here.parent,p.parse_args().out)

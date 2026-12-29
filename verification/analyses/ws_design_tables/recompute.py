"""Recompute ranks, class contributions, the comparison over the first 71 epochs and two probes on WildScenes."""
from pathlib import Path
from decimal import Decimal as D
from collections import defaultdict
from statistics import mean
import argparse
import csv

ROOT = Path(__file__).resolve().parent
SEEDS = (43, 44)
A, B, M = 'AB-A', 'AB-B', 'P1-Mass'
P, S = 'PaRC-Up', 'PaRC-Up-Self'
TOL = D('1e-9')


def rows(name):
    folder = ROOT.parent/'ws_contrasts' if name in ('epochs.csv', 'runs.csv') else ROOT
    with (folder/'data'/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table(header, data):
    data = list(data)
    assert all(len(row) == len(header.split()) for row in data)
    return [header.split()] + [[format(v, '.10f') if isinstance(v, D)
                                else str(v) for v in row] for row in data]


def check_scores():
    records = rows('runs.csv')
    inventory = {(r['model'], int(r['seed'])): r for r in records}
    assert len(records) == len(inventory) == 30
    assert all(int(inventory[m,s]['parameters']) == 26565155 for m in (A,B) for s in SEEDS)
    assert inventory[B,43]['status'] == 'partial'
    assert all((r['status'], int(r['observed_epochs'])) ==
               (('partial',71) if key == (B,43) else ('complete',80))
               for key, r in inventory.items())
    series = defaultdict(dict)
    for row in rows('epochs.csv'):
        key = row['model'], int(row['seed'])
        epoch = int(row['epoch'])
        assert epoch not in series[key] and key[0] != B
        series[key][epoch] = D(row['mIoU17_pct']), D(row['mIoU15_pct'])
    assert len(series) == 28
    blends = defaultdict(dict)
    for row in rows('blend_epochs.csv'):
        key = {'AB-A-Local': A, 'AB-B-BlockMean': B, M:M}[row['method']], int(row['seed'])
        epoch = int(row['epoch'])
        assert epoch not in blends[key]
        values = tuple(D(row[c]) for c in ('mIoU17_pct','mIoU15_pct','BF1_17_pct','PA17_pct'))
        blends[key][epoch] = values
        if key[0] == B:
            series[key][epoch] = values[:2]
        else:
            assert series[key][epoch] == values[:2]
    assert set(series) == set(inventory)
    assert set(blends) == {(m,s) for m in (A,B,M) for s in SEEDS}
    selected = {}
    for key, fit in series.items():
        record = inventory[key]
        n = int(record['observed_epochs'])
        assert sorted(fit) == list(range(1, n+1))
        if key in blends:
            assert set(fit) == set(blends[key])
        best = max(sorted(fit), key=lambda e: fit[e][0])
        assert best == int(record['epoch_at_best_observed17'])
        for i, col in enumerate(('best_observed17_pct','rescore15_pct')):
            assert abs(fit[best][i]-D(record[col])) <= TOL
        selected[key] = best
        if n == 80:
            assert abs(mean(fit[e][1] for e in range(71,81))-D(record['tail15_pct'])) <= TOL
    return series, selected, blends


def blend_tables(blends):
    n = min(len(fit) for fit in blends.values())
    assert n == 71
    raw, windows = [], []
    for left,right in ((A,B),(A,M),(B,M)):
        for i, name in enumerate(('mIoU17','mIoU15','BF1_17','PA17')):
            diff = {s: {e: blends[left,s][e][i]-blends[right,s][e][i]
                        for e in range(1,n+1)} for s in SEEDS}
            if i == 1:
                for s in SEEDS:
                    for e, value in diff[s].items():
                        raw.append([left,right,s,e,blends[left,s][e][i],blends[right,s][e][i],value])
            for start,stop in [(1,n),(1,60),(62,n),(1,20),(21,40),(41,60),(61,n)]:
                v = [[diff[s][e] for e in range(start,stop+1)] for s in SEEDS]
                x,y = map(mean, v)
                w = [sum(q > 0 for q in seed) for seed in v]
                ties = [seed.count(0) for seed in v]
                if (left,right,i,start,stop)==(A,B,1,1,n):
                    assert w == [54,53] and round(mean((x,y)),4)==D('.4242')
                windows.append([left,right,name,start,stop,stop-start+1,x,y,mean((x,y)),*w,*ties])
    return {
        'ab_matched.csv': table('left right seed epoch left_mIoU15_pct right_mIoU15_pct delta_pp',raw),
        'ab_windows.csv': table('left right metric start end n s43_pp s44_pp mean_pp wins43 wins44 ties43 ties44',windows)
    }


def ranks(series, selected):
    """Rank configurations by means of scores. Never average the ranks."""
    methods = sorted({m for m,s in series if m != B})
    assert len(methods) == 14
    def rowset(epochs=None):
        def score(m,s):
            if epochs is None:
                return series[m,s][selected[m,s]][1]
            return mean(series[m,s][e][1] for e in epochs)
        scores = {}
        for m in methods:
            p = [score(m,s) for s in SEEDS]
            scores[m] = [*p,mean(p)]
        out = {}
        for m in methods:
            rank = [1+sum(scores[other][i]>scores[m][i] for other in methods)
                    for i in range(3)]
            out[m] = scores[m]+rank
        return out
    summaries, trajectories = [], []
    for n in (0,1,5,10,20):
        name = {0:'Sel15',1:'Last15',10:'Tail15'}.get(n, 'last_'+str(n))
        ranked = rowset(range(81-n,81) if n else None)
        if n == 0:
            assert ranked[P][3:] == [2,4,1] and ranked[A][-1] == 3
        else:
            assert ranked[A][3:] == [1,1,1]
            assert ranked[P][-1] == (6 if n <= 5 else 5)
        for m in sorted(methods,key=lambda m:ranked[m][-1]):
            summaries.append([name,m,*ranked[m]])
    for e in range(1,81):
        ranked = rowset([e])
        assert len({ranked[m][-1] for m in methods}) == 14
        for m in methods:
            trajectories.append([e,m,*ranked[m]])
    overview = []
    for m in methods:
        first = [t[0] for t in trajectories if t[1] == m and t[-1] == 1]
        overview.append([m,len(first),sum(e > 60 for e in first)])
    assert next(i[1:] for i in overview if i[0] == A) == [31,20]
    assert next(i[1] for i in overview if i[0] == P) == 5
    header = 'model s43_pct s44_pct mean_pct rank43 rank44 rank_of_mean'
    return {
        'rank_endpoints.csv':table('window '+header,summaries),
        'rank_each_epoch.csv':table('epoch '+header,trajectories),
        'rank_leads.csv':table('model first_of_80 first_in_last_20',overview)
    }


def probe_checks():
    probes = []
    for filename,protocol,score in (
        ('label_assisted_probe.csv','train64_fixed17','miou_fixed17_percent'),
        ('context_head_probe.csv','development64_GT_present','panel_miou_gt_present_percent')):
        source=rows(filename)
        assert all(int(r['images'])==64 for r in source)
        for left,right in (('select','mass'),('select','native'),('mass','native')):
            for metric,col in (('mIoU',score),('PA','PA_percent')):
                d=[]
                for s in SEEDS:
                    data={r['condition'].lower(): D(r[col]) for r in source if int(r['seed'])==s}
                    d.append(data[left]-data[right])
                probes.append([protocol,left,right,metric,*d,mean(d)])
    return {'probe_panels.csv':table('protocol left right metric s43_pp s44_pp mean_pp',probes)}



def class_checks(series, selected):
    byclass = defaultdict(dict)
    support = {}
    for row in rows('selected_classes.csv'):
        alias = {'CTRL-DyLocal':P,'AB-A-Local':A}
        key = alias.get(row['method'],row['method']),int(row['seed'])
        assert int(row['classes']) == 15
        assert int(row['epoch']) == selected[key]
        label = row['category']
        pixels = int(row['GT_pixels'])
        assert label not in byclass[key]
        assert support.setdefault(label, pixels) == pixels
        byclass[key][label] = D(row['IoU_pct'])
    assert len(byclass) == 16 and len(support) == 15
    for k, scores in byclass.items():
        assert set(scores) == set(support)
        assert abs(mean(scores.values()) - series[k][selected[k]][1]) <= TOL
    contrasts, influence = [], []
    for m, n in [(P,'A1'),(A,M),('A2','A0'),(P,'P1-Select'),(P,'A3-F'),(P,A)]:
        values = {}
        wins = losses = 0
        for label in sorted(support):
            a, b = [byclass[m,s][label]-byclass[n,s][label] for s in SEEDS]
            values[label] = mean((a,b))
            wins += min(a,b)>0
            losses += max(a,b)<0
        ordered = sorted(values,key=lambda k: -values[k])
        for i,label in enumerate(ordered):
            a, b = [byclass[m,s][label]-byclass[n,s][label] for s in SEEDS]
            contrasts.append([m,n,label,support[label],a,b,values[label],values[label]/15,
                              mean(v for k,v in values.items() if k!=label)])
        g = [mean(values[k] for k in ordered[i:]) for i in range(3)]
        influence.append([m,n,*g,ordered[0],ordered[1],wins,losses])
    return {
        'class_deltas.csv':table('left right category gt_pixels s43_pp s44_pp mean_pp contribution_pp omit_pp',contrasts),
        'class_sensitivity.csv':table('left right mean15_pp omit1_pp omit2_pp top1 top2 positive_both negative_both',influence)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions to run consistency checks.')
    series, peaks, blends = check_scores()
    tabs = {**blend_tables(blends), **ranks(series,peaks), **probe_checks(), **class_checks(series,peaks)}
    args.out.mkdir(parents=True,exist_ok=True)
    for name, values in tabs.items():
        with (args.out/name).open('w',encoding='utf8',newline='') as f:
            csv.writer(f,lineterminator='\n').writerows(values)
    print('WS checks passed. 14 complete configurations, 71 common blend epochs and two panels of 64 images.')

if __name__=='__main__':
    main()

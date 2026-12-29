"""Recompute paired differences among the 36 earlier WildScenes runs from their logged scores."""
import argparse
import csv
from collections import Counter
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCORES = ('selected_pct', 'last_pct', 'tail_pct')


def read(name):
    with (ROOT / 'data' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def run_id(n):
    return 'WS%02d' % n


def verify(rows):
    require([r['id'] for r in rows] == [run_id(i) for i in range(1, 37)], 'Inventory order')
    require(Counter((r['series'], r['seed']) for r in rows) == {
        ('position','42'): 13, ('four_block_repeat','43'): 2,
        ('two_block','43'): 6, ('two_block','44'): 3,
        ('pre_OCR','43'): 6, ('pre_OCR','44'): 6}, 'Unexpected series / seed coverage')
    require(len({(r['series'], r['seed'], r['configuration']) for r in rows}) == 36, 'Duplicate fit')
    for r in rows:
        for key in SCORES:
            require(D(0) <= D(r[key]) <= D(r['selected_pct']) <= D(100), r['id'] + ' / ' + key)
        require(1 <= int(r['selected_epoch']) <= int(r['epochs']) == 80, r['id'] + ' / epoch')


def calculate():
    rows = read('runs.csv')
    verify(rows)
    by_id = {r['id']:r for r in rows}
    direct = {r['seed']:D(r['R3_minus_GSA_selected_pp']) for r in read('paired_check.csv')}
    require(set(direct) == {'43','44'}, 'Missing encoder checks')
    contrasts = []
    def add(a,b,category):
        x,y = by_id[a],by_id[b]
        require((x['series'],x['seed']) == (y['series'],y['seed']), 'Incompatible reference')
        require(a != b, 'Self contrast')
        scores = [D(x[field])-D(y[field]) for field in SCORES]
        source = 'inventory'
        if (x['series'],x['configuration'],y['configuration']) == ('two_block','R3_s2_b2_k4','GSA'):
            require(abs(scores[0]-direct[x['seed']]) <= D('0.000001'), 'Encoder difference')
            scores[0] = direct[x['seed']]
            source = 'paired_check'
        contrasts.append([x['series'], x['seed'], category, a, b,
                          x['configuration'],y['configuration'],x['selected_epoch'],y['selected_epoch'],
                          *scores,source])
    for r in rows:
        if r['control_id']:
            require(by_id[r['control_id']]['configuration'] == r['control'], 'Comparator name')
            add(r['id'],r['control_id'],'reference')
    more = {'intact_backbone':[(3,1),(5,1),(7,1),(13,1)],
            'coarse_update':[(13,9)],
            'reference_type':[(13,10)],
            'iterations':[(12,11),(13,12),(13,11)],
            'value_path':[(18,17),(21,20),(22,17),(18,22)],
            'four_groups_vs_one':[(29,28),(35,34)],
            'one_step_vs_four':[(30,29),(36,35)],
            'robust_vs_quadratic':[(29,27),(35,33)],
            'one_step_vs_fusion':[(30,26),(36,32)]}
    for name,pairs in more.items():
        for a,b in pairs:
            add(run_id(a),run_id(b),name)
    require(len({(r[3],r[4]) for r in contrasts}) == len(contrasts), 'Duplicate contrast')
    out = {'contrasts.csv':[['series','seed','comparison','left_id','right_id','left','right',
                             'left_epoch','right_epoch','selected_delta_pp','last_delta_pp',
                             'tail_delta_pp','selected_delta_source'],*contrasts]}
    # All pre-OCR configurations have both seeds. The L0 score supplies a within-series reference.
    names = ('L0','C0','Q4','P1_4','P4_4','P4_1')
    ocr = [r for r in rows if r['series'] == 'pre_OCR']
    check = read('pre_ocr_check.csv')
    require([r['configuration'] for r in check] == list(names), 'OCR summary order')
    means = {}
    table = [['configuration',*SCORES,'selected_delta_pp','last_delta_pp','tail_delta_pp']]
    for name,old in zip(names,check):
        sub = [r for r in ocr if r['configuration'] == name]
        require([r['seed'] for r in sub] == ['43','44'], name)
        means[name] = [sum(D(r[key]) for r in sub)/2 for key in SCORES]
        deltas = [a-b for a,b in zip(means[name],means['L0'])]
        table.append([name,*means[name],*deltas])
        rec = dict(zip(table[0],table[-1]))
        require(all(D(old[key]) == rec[key] for key in old if key!='configuration'), 'OCR mismatch '+name)
    out['pre_ocr.csv'] = table
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    results = calculate()
    for name,table in results.items():
        args.out.mkdir(exist_ok=True, parents=True)
        with (args.out/name).open('w',encoding='utf-8',newline='') as f:
            csv.writer(f).writerows(table)
        print(name, len(table)-1, 'rows')


if __name__ == '__main__':
    main()

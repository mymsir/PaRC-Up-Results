"""Recompute the paired differences between WildScenes decoders from the scores of every epoch."""
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path
import argparse
import csv
import io

BASE = Path(__file__).resolve().parent
SEEDS = (43, 44)
P, F, M, B = 'PaRC-Up', 'PaRC-Up-Self', 'P1-Mass', 'AB-A'
MODELS = ('A0', 'A1', 'A2', 'A2-self', 'A1-Global', 'A3-FMean', 'A3-F',
          'A3-G-FVcontrol', 'A3-G', M, 'P1-Select', B, P, F)
PAIRS = [(P, m) for m in MODELS if m != P] + [
    ('A2', 'A0'), (B, M), ('A2', 'A2-self'), ('P1-Select', M),
    ('A3-F', 'A1'), ('A3-F', 'A3-FMean'), ('A3-G', 'A3-G-FVcontrol'),
    (M, 'A1'), (F, 'A1')]
TAIL = tuple(range(71, 81))
METRICS = ('Best17', 'Sel15', 'Tail15')
FILES = {}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def mean(values):
    seq = list(values)
    return sum(seq) / len(seq)


def read(name):
    with (BASE / 'data' / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(name, fields, rows):
    f = io.StringIO(newline='')
    w = csv.writer(f, lineterminator='\n')
    w.writerow(fields.split())
    for row in rows:
        w.writerow([format(v, 'f') if isinstance(v, D) else v for v in row])
    FILES[name + '.csv'] = f.getvalue()


def earlier():
    early = read('early')
    require(Counter(r['stage'] for r in early) ==
            {'position_scan': 15, 'encoder': 9, 'pre_OCR': 12}, 'Early inventory')
    require(all(int(r['epochs']) == 80 for r in early), 'Early completeness')
    by_key = {(r['stage'], r['configuration'], int(r['seed'])): r for r in early}
    require(len(early) == len(by_key), 'Duplicate early run')
    direct = {int(r['seed']): D(r['R3_minus_GSA_selected_pp']) for r in read('encoder_check')}
    rows = []
    for stage, left, right in [('encoder', 'R3_s2_b2_k4', 'GSA'), ('pre_OCR', 'P4_1', 'L0')]:
        values = []
        for s in SEEDS:
            a, b = (by_key[stage, model, s] for model in (left, right))
            selected = D(a['selected_pct']) - D(b['selected_pct'])
            if stage == 'encoder':
                # The matched-pair export has more precision than the inventory.
                require(abs(selected - direct[s]) <= D('0.000001'), 'R3 vs GSA')
                selected = direct[s]
            tail = D(a['tail_pct']) - D(b['tail_pct'])
            values.append((selected, tail))
            rows.append([stage, left, right, s, selected, tail])
        rows.append([stage, left, right, 'mean', *map(mean, zip(*values))])
    write('early_checks', 'stage left right seed selected_delta_pp tail_delta_pp', rows)
    split = read('split')
    require(len(split) == 2, 'Partition count')
    for row in split:
        counts = sum(int(row[k]) for k in ('train_list', 'val_list', 'test_list', 'unlisted'))
        require(counts == int(row['total']), 'Partition sum')
    require({r['partition']: (int(r['total']), int(r['test_list'])) for r in split}
            == {'train': (7461, 1520), 'development': (1845, 613)}, 'Split membership')


def decoder():
    runs = read('runs')
    meta = {(r['model'], int(r['seed'])): r for r in runs}
    allowed = {(m, s) for m in MODELS for s in SEEDS}
    require(len(meta) == len(runs) == 30 and set(meta) == allowed | {('AB-B', s) for s in SEEDS},
            'Decoder inventory')
    for k, r in meta.items():
        status = ('partial', 71) if k == ('AB-B', 43) else ('complete', 80)
        require((r['status'], int(r['observed_epochs'])) == status, 'Availability ' + str(k))
    curves = defaultdict(dict)
    for r in read('epochs'):
        k = r['model'], int(r['seed'])
        e = int(r['epoch'])
        require(e not in curves[k], 'Duplicate epoch')
        pair = D(r['mIoU17_pct']), D(r['mIoU15_pct'])
        require(all(0 <= v <= 100 for v in pair), 'Score range')
        curves[k][e] = pair
    require(set(curves) == allowed, 'Unexpected or missing fit')
    params, peaks, scores = {}, {}, {}
    rows = []
    for m in MODELS:
        params[m] = int(meta[m, 43]['parameters'])
        for s in SEEDS:
            k = m, s
            c, r = curves[k], meta[k]
            require(params[m] == int(r['parameters']), 'Parameter mismatch')
            require(sorted(c) == list(range(1, 81)), 'Epoch sequence ' + str(k))
            best = max(sorted(c), key=lambda e: c[e][0])
            peaks[k] = best
            scores[k] = (c[best][0], c[best][1], mean(c[e][1] for e in TAIL))
            require(best == int(r['epoch_at_best_observed17']), 'Selection ' + str(k))
            for value, field in zip(scores[k], ['best_observed17_pct', 'rescore15_pct', 'tail15_pct']):
                require(abs(value - D(r[field])) <= D('1e-9'), 'Mismatch ' + str(k) + field)
            rows.append([m, s, params[m], best, *scores[k]])
    write('endpoints', 'model seed parameters best17_epoch Best17_pct Sel15_pct Tail15_pct', rows)

    def contrast(left, right):
        values = []
        prefix = [left, right]
        dp = params[left] - params[right]
        for s in SEEDS:
            delta = tuple(a - b for a, b in zip(scores[left, s], scores[right, s]))
            values.append(delta)
            yield prefix + [s, dp, peaks[left, s], peaks[right, s], *delta]
        yield prefix + ['mean', dp, '', '', *map(mean, zip(*values))]

    require(len(PAIRS) == len(set(PAIRS)) == 22, 'Duplicated comparison')
    header = 'left right seed parameters_delta left_best17_epoch right_best17_epoch ' + ' '.join(
        k + '_delta_pp' for k in METRICS)
    write('contrasts', header, (r for a, b in PAIRS for r in contrast(a, b)))
    write('vs_A1', header, (r for m in MODELS for r in contrast(m, 'A1')))

    series, counts = [], []
    for a, b in [(P, 'A1'), (B, M)]:
        for s in SEEDS:
            deltas = []
            for e in TAIL:
                x, y = curves[a, s][e][1], curves[b, s][e][1]
                diff = x - y
                series.append([a, b, s, e, x, y, diff])
                deltas.append(diff)
            require(mean(deltas) == scores[a, s][2] - scores[b, s][2], 'Inconsistent tail')
            counts.append([a, b, s, sum(v > 0 for v in deltas), sum(v == 0 for v in deltas),
                           sum(v < 0 for v in deltas), min(deltas), mean(deltas), max(deltas)])
    write('tail_by_epoch', 'left right seed epoch left15_pct right15_pct delta_pp', series)
    write('tail_counts', 'left right seed positive zero negative minimum_pp mean_pp maximum_pp', counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=BASE / 'results')
    args = parser.parse_args()
    earlier()
    decoder()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, content in FILES.items():
        (args.out / name).write_bytes(content.encode('utf-8'))
    print('14 decoder configurations, 28 paired fits, 2,240 epoch scores, 22 unique main contrasts.')
    print(FILES['tail_counts.csv'], end='')


if __name__ == '__main__':
    main()

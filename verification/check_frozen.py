"""Check archived Fixed635 point contrasts from aggregate score tables."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / 'pooled'


def equal(left, right):
    np.testing.assert_allclose(left, right, atol=2e-9, rtol=0, equal_nan=False)


def run():
    scores = pd.read_csv(DATA / 'overall.csv', dtype={'seed': str}).set_index(
        ['seed', 'mask', 'mode'], verify_integrity=True)
    if len(scores) != 450 or not np.isfinite(scores.to_numpy()).all():
        raise ValueError('Incomplete score table')
    equal(scores.loc['mean_43_44'], (scores.loc['43'] + scores.loc['44']) / 2)
    swaps = pd.read_csv(DATA / 'substitution_scale.csv', dtype={'seed': str})
    if len(swaps) != 480 or swaps.duplicated(['seed','mask','contrast','metric']).any():
        raise ValueError('Missing or duplicated contrast')
    for s in swaps.itertuples():
        a, b = s.contrast.split('-')
        equal(scores.at[(s.seed, s.mask, a), s.metric] -
              scores.at[(s.seed, s.mask, b), s.metric], s.delta_pp)

    cross = pd.read_csv(DATA / 'cross_rule.csv', dtype={'seed': str})
    if len(cross) != 9 or cross.duplicated(['seed','scale']).any():
        raise ValueError('Missing or duplicated matching contrast')
    for row in cross.itertuples():
        def contrast(method):
            def band(direction, source):
                mode = f'{method}_{row.scale}_{direction}_{source}'
                x = scores.loc[row.seed, 'crop', mode]
                return x.PA_0_2 - x.PA_ge6
            return np.mean([band(d,'H') - band(d,'U') for d in ('pp','mm')])
        a, b = contrast('input'), contrast('res')
        equal([a, b, b-a, 100*(1-abs(b/a))],
              [row.input_pp, row.residual_pp, row.delta_pp, row.magnitude_reduction_pct])

    # Only the two-seed arithmetic is checked for archived deletion contrasts.
    deletion = pd.read_csv(DATA / 'frozen_deletion.csv', dtype={'run': str})
    table = deletion.pivot(index=['contrast','metric'], columns='run', values='estimate_pp')
    if table.shape != (70, 3):
        raise ValueError('Incomplete deletion table')
    equal(table['mean'], (table['43'] + table['44']) / 2)
    print('Fixed635 aggregate score checks passed. 480 contrasts, 9 matching rows, 70 paired means.')


if __name__ == '__main__':
    run()

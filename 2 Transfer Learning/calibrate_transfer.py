"""Validation-selected regularized correction for already seen crystals and molecules."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from transfer_learning import ROOT, EXPERIMENTS, table, save_json


def read(folder, part):
    with (folder / 'evaluation' / f'{part}_predictions.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    return rows, np.array([float(r['actual_eV']) for r in rows]), np.array([float(r['predicted_eV']) for r in rows])


def features(rows, columns):
    return np.array([[1., *[float(row[key] == value) for key, value in columns]] for row in rows])


def fit(folder):
    rows, y, pred = read(folder, 'train')
    val, vy, vp = read(folder, 'val')
    columns = sorted({(k, r[k]) for r in rows for k in ('crystal', 'molecule')})
    x, v = features(rows, columns), features(val, columns)
    # Include the unchanged tower. All coefficients come from training rows only.
    candidates = [(np.mean((vy-vp)**2), 1., None, np.zeros(x.shape[1]))]
    for weight in (1., .75, .5, .25):
        for alpha in (.1, 1., 10., 100.):
            penalty = np.eye(x.shape[1]) * alpha
            penalty[0, 0] = 0
            beta = np.linalg.solve(x.T @ x + penalty, x.T @ (y-weight*pred))
            candidates.append((np.mean((vy-weight*vp-v@beta)**2), weight, alpha, beta))
    mse, weight, alpha, beta = min(candidates, key=lambda c: c[0])
    return dict(columns=columns, beta=beta.tolist(), tower_weight=weight, alpha=alpha,
                validation_mse=float(mse), baseline_validation_mse=float(candidates[0][0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--reference', type=Path, help='Optional directory containing external test results')
    parser.add_argument('--compare', type=Path, help='Earlier offset-corrected run with the same data splits')
    args = parser.parse_args()
    root = ROOT / args.run
    out = root / 'calibration'
    out.mkdir(exist_ok=True)
    models = {i: fit(root / spec[0]) for i, spec in EXPERIMENTS.items()}
    save_json(out / 'models.json', models)
    results = []
    for i, model in models.items():
        folder = root / EXPERIMENTS[i][0]
        rows, y, p = read(folder, 'test')
        adjusted = p * model['tower_weight'] + features(rows, model['columns']) @ model['beta']
        target = None
        if args.reference:
            archive = 'new_data' if i == '01' else f'new_data_01{int(i)+3:02d}'
            ref = ROOT / args.reference / archive / 'transfer_learning_results/test_results.json'
            target = json.loads(ref.read_text())['r2']
        mse = np.mean((adjusted-y)**2)
        results.append(dict(experiment=i, target_r2=target, tower_r2=1-np.mean((p-y)**2)/y.var(),
                            calibrated_r2=1-mse/y.var(), mae=np.mean(abs(adjusted-y)), rmse=np.sqrt(mse),
                            tower_weight=model['tower_weight'], alpha=model['alpha']))
        table(out / f'exp{i}.csv', [dict(pair_id=r['pair_id'], actual_eV=a, tower_eV=b, calibrated_eV=c)
                                   for r, a, b, c in zip(rows, y, p, adjusted, strict=True)])
    table(out / 'comparison.csv', results)
    if args.compare:
        previous = ROOT / args.compare
        with (previous / 'calibration/comparison.csv').open(newline='') as f:
            earlier = {r['experiment']: r for r in csv.DictReader(f)}
        summary = []
        for row in results:
            i = row['experiment']
            folder = EXPERIMENTS[i][0]
            def read_split(base):
                return json.loads((base / folder / 'splits.json').read_text())
            if read_split(root) != read_split(previous):
                raise ValueError(f'Experiment {i} has different splits')
            summary.append(dict(experiment='Exp'+i, target=row['target_r2'],
                                offset=earlier[i]['tower_r2'], offset_calibrated=earlier[i]['calibrated_r2'],
                                refreshed=row['tower_r2'], refreshed_calibrated=row['calibrated_r2'],
                                refreshed_gap=None if row['target_r2'] is None else row['tower_r2']-row['target_r2']))
        table(root / 'comparison/target_comparison.csv', summary)
    print(out)


if __name__ == '__main__':
    main()

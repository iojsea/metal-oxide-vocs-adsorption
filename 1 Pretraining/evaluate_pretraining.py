"""Evaluate an original-mode pretraining run without changing its checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from train import ROOT, STAGE, RESULTS, AdsorptionEnergyPredictor, CudaGraphCache, run_epoch
from adsorption_energy_prediction.data.dataset import AdsorptionDataset, input_key


def write_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def figures(out, history, best, results, metrics):
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .18, 'axes.axisbelow': True})
    blue, red, green = '#17639a', '#c44c32', '#008576'

    def save(fig, name):
        fig.savefig(out / (name + '.png'), dpi=300, bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    for ax, field, label in zip(axes.flat, ('loss', 'mae', 'rmse', 'r2'),
                                ('Mean batch MSE (eV²)', 'MAE (eV)', 'RMSE (eV)', 'R²')):
        for split, c in [('train', blue), ('val', red)]:
            ax.plot(history['epoch'], history[split + '_' + field], color=c, label=split)
        ax.axvline(best, color=green, ls='--', label=f'Best: {best}')
        ax.set(xlabel='Epoch', ylabel=label)
    axes[0, 0].legend()
    save(fig, 'training_curves')

    for names, filename in [(('test',), 'parity_plot'), (('train', 'test'), 'train_test_scatter')]:
        fig, axes = plt.subplots(1, len(names), figsize=(5.4 * len(names), 5), layout='constrained', squeeze=False)
        lo = min(a.min() for name in names for a in results[name])
        hi = max(a.max() for name in names for a in results[name])
        for ax, name in zip(axes.flat, names):
            y, p = results[name]
            ax.scatter(y, p, s=4, alpha=.22, color=blue if name == 'train' else green, linewidths=0)
            ax.plot([lo, hi], [lo, hi], '--', color=red, lw=1)
            ax.set(aspect='equal', xlabel='Actual adsorption energy (eV)', ylabel='Predicted energy (eV)',
                   title=f'{name.title()}   |   n = {len(y):,}   |   R² = {metrics[name]["r2"]:.4f}')
        save(fig, filename)

    y, p = results['test']
    err = p - y
    fig, ax = plt.subplots()
    ax.scatter(y, err, s=5, alpha=.25, color=blue, linewidths=0)
    ax.axhline(0, ls='--', color=red)
    ax.set(xlabel='Actual adsorption energy (eV)', ylabel='Predicted minus actual (eV)', title='Test residuals')
    save(fig, 'residual_plot')
    fig, ax = plt.subplots()
    ax.hist(err, bins=70, color=green)
    ax.axvline(0, ls='--', color=red)
    ax.set(xlabel='Predicted minus actual (eV)', ylabel='Samples', title='Test residual distribution')
    save(fig, 'residual_distribution')
    fig, ax = plt.subplots()
    for (name, (actual, pred)), color in zip(results.items(), (blue, red, green)):
        ax.step(np.sort(abs(pred - actual)), np.arange(1, len(pred)+1) / len(pred),
                where='post', label=name, color=color)
    ax.legend()
    ax.set(xlabel='Absolute error (eV)', ylabel='Cumulative fraction', title='Absolute error distribution')
    save(fig, 'error_cdf')
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.floor(y).astype(int)
    for b in np.unique(bins):
        mask = bins == b
        bar = ax.bar(b + .5, abs(err[mask]).mean(), color=blue)
        ax.bar_label(bar, labels=[str(mask.sum())], fontsize=8, padding=3)
    ax.set_xticks(np.arange(bins.min(), bins.max()+2))
    ax.margins(y=.15)
    ax.set(xlabel='Actual adsorption energy (eV)', ylabel='MAE (eV)', title='Test MAE by 1 eV interval (labels: sample count)')
    save(fig, 'energy_interval_error')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='Run directory; defaults to latest completed original run')
    requested = parser.parse_args().run
    if requested is None:
        run = max((p.parent for p in RESULTS.glob('original_*/test_metrics.json')), default=None)
        if run is None:
            parser.error('No completed original run found')
    else:
        run = ROOT / requested
    print('Evaluating:', run, flush=True)
    best = torch.load(run / 'best_model.pt', map_location='cpu', weights_only=True)
    config = best['config']
    if config.get('mode') != 'original' or config['smoke']:
        raise ValueError('Expected a full original-mode experiment')
    splits = json.loads((STAGE / 'Data/splits' / config['split']).read_text())
    last = torch.load(run / 'last.pt', map_location='cpu', weights_only=True)
    ds = AdsorptionDataset()
    if splits != last['splits'] or sorted(sum(splits.values(), [])) != list(range(len(ds))) or last['config'] != config:
        raise ValueError('Checkpoint, split or dataset mismatch')
    device = torch.device('cuda')
    model = AdsorptionEnergyPredictor(dropout=config['dropout']).to(device)
    model.load_state_dict(best['model_state_dict'])
    model.eval()
    cache = CudaGraphCache(ds)

    def predict(ids, name):
        loader = DataLoader(ids, batch_size=config['batch_size'], shuffle=False, collate_fn=cache)
        stats, y, p = run_epoch(model, loader, device, name)
        return stats, y.numpy(), p.numpy()

    history = np.genfromtxt(run / 'history.csv', delimiter=',', names=True, ndmin=1)
    ref = json.loads((run / 'test_metrics.json').read_text())
    if best['epoch'] != ref['best_epoch'] or best['epoch'] != history['epoch'][history['val_loss'].argmin()]:
        raise ValueError('Best epoch mismatch')
    metrics, results = {}, {}
    for name in ('test', 'val', 'train'):
        stats, y, p = predict(splits[name], name)
        if name == 'test':
            saved = np.genfromtxt(run / 'test_predictions.csv', delimiter=',', names=True)
            np.testing.assert_array_equal(saved['index'], splits[name])
            np.testing.assert_array_equal(saved['actual_eV'], y)
            np.testing.assert_allclose(saved['predicted_eV'], p, atol=1e-5, rtol=0)
            for key, value in stats.items():
                np.testing.assert_allclose(value, ref[key], atol=1e-6, rtol=0)
        if name == 'val':
            np.testing.assert_allclose(stats['loss'], best['best_val_loss'], atol=1e-6, rtol=0)
        err = p - y
        stats.update(max_error=float(abs(err).max()), mean_residual=float(err.mean()),
                     std_residual=float(err.std()), pearson_r=float(np.corrcoef(y, p)[0, 1]),
                     median_ae=float(np.median(abs(err))))
        results[name] = y, p
        metrics[name] = stats

    # Restore row order after shuffling so the comparison is sample by sample.
    ids = np.asarray(splits['test'])
    order = np.random.default_rng(42).permutation(len(ids))
    shuffled, _, alt = predict(ids[order].tolist(), 'Batch check')
    aligned = alt[np.argsort(order)]
    delta = abs(aligned - results['test'][1])
    keys = [input_key(row) for row in ds.data_list]
    seen = {keys[i] for i in splits['train']}
    overlap = sum(keys[i] in seen for i in ids)
    checks = dict(best_epoch=best['epoch'], batch_size=config['batch_size'], residual='predicted - actual (eV)',
                  max_saved_prediction_difference_eV=float(abs(saved['predicted_eV']-results['test'][1]).max()),
                  test_seen_in_train=overlap, overlap_fraction=overlap/len(ids), shuffle_seed=42,
                  changed_over_1e_5_eV=int((delta > 1e-5).sum()), mean_change_eV=float(delta.mean()),
                  max_change_eV=float(delta.max()), shuffled_test_r2=shuffled['r2'])
    out = run / 'evaluation'
    out.mkdir(exist_ok=True)
    for filename, obj in [('metrics', metrics), ('diagnostics', checks)]:
        (out / (filename + '.json')).write_text(json.dumps(obj, indent=2, allow_nan=False))
        print(obj, flush=True)
    write_csv(out / 'metrics.csv', ['split', *metrics['test']], ([k, *v.values()] for k, v in metrics.items()))
    write_csv(out / 'batch_check.csv', ['index', 'original_eV', 'shuffled_eV', 'abs_change_eV'],
              zip(ids, results['test'][1], aligned, delta, strict=True))
    header = ['index', 'split', 'actual_eV', 'predicted_eV', 'residual_eV', 'absolute_error_eV',
              'crystal', 'molecule', 'miller_h', 'miller_k', 'miller_l', 'input_seen_in_train']
    rows = []
    for name, (y, p) in results.items():
        part = [[i, name, a, b, b-a, abs(b-a), *keys[i][:2], *keys[i][2], keys[i] in seen]
                for i, a, b in zip(splits[name], y, p, strict=True)]
        write_csv(out / (name + '_predictions.csv'), header, part)
        rows.extend(part)
    write_csv(out / 'all_predictions.csv', header, sorted(rows))
    figures(out / 'figures', history, best['epoch'], results, metrics)
    print('Saved:', out)


if __name__ == '__main__':
    main()

"""Verify saved transfer runs and compare batched predictions with single-pair inference."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from transfer_learning import ROOT, transfer_dataset, AdsorptionEnergyPredictor, collate_graphs, load, save_json, table
from transfer_learning import EXPERIMENTS, source_path, transfer_collate
from matplotlib import pyplot as plt


@torch.inference_mode()
def check(folder, parent=None):
    state = load(folder / 'best_model.pt')
    cfg = state['config']
    source = source_path(cfg['source'])
    if parent and source != parent / 'best_model.pt':
        raise ValueError(f'Unexpected source for {folder.name}')
    original = load(source)
    if original['epoch'] != cfg['source_epoch']:
        raise ValueError('Source epoch mismatch')
    model = AdsorptionEnergyPredictor(per_graph_mean=cfg.get('per_graph_mean', False)).eval()
    model.load_state_dict(state['model_state_dict'])
    for key, value in model.named_parameters():
        if cfg['frozen'] and key.startswith(cfg['frozen'] + '.') and not torch.equal(value, original['model_state_dict'][key]):
            raise ValueError(f'Frozen weights changed: {key}')
    ds = transfer_dataset(cfg['dataset'])
    splits = json.loads((folder / 'splits.json').read_text())
    if sorted(sum(splits.values(), [])) != list(range(len(ds))):
        raise ValueError('Incomplete or overlapping splits')
    history = np.genfromtxt(folder / 'history.csv', names=True, delimiter=',', ndmin=1)
    skipped = int(cfg.get('historical_tail', False) and cfg['train_batch_sizes'][-1] == 1)
    if (len(history) != cfg['epochs'] or history['val_loss'].argmin()+1 != state['epoch']
            or not np.all(history['train_n'] == len(splits['train']) - skipped)):
        raise ValueError('Training history mismatch')
    out = folder / 'evaluation'
    metrics = json.loads((out / 'metrics.json').read_text())
    for split, ids in splits.items():
        with (out / f'{split}_predictions.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        if [int(r['index']) for r in rows] != ids:
            raise ValueError(f'{split} order mismatch')
        y = np.array([float(r['actual_eV']) for r in rows])
        p = np.array([float(r['predicted_eV']) for r in rows])
        np.testing.assert_allclose(y, [ds[i][1].item() for i in ids], atol=0, rtol=0)
        mse = np.mean((p-y)**2)
        for k, v in dict(mae=abs(p-y).mean(), mse=mse, rmse=mse**.5, r2=1-mse/y.var()).items():
            np.testing.assert_allclose(metrics[split][k], v, atol=1e-10, rtol=0)

    def predict(bs):
        batches = DataLoader(Subset(ds, splits['test']), batch_size=bs, collate_fn=transfer_collate(cfg))
        return torch.cat([model(x) for x, _ in batches]).double().numpy()

    with (out / 'test_predictions.csv').open(newline='') as f:
        test = list(csv.DictReader(f))
    batched = predict(cfg['batch_size'])
    np.testing.assert_allclose(batched, [float(r['predicted_eV']) for r in test], atol=1e-4, rtol=0)
    single = predict(1)
    if cfg['neighbor_indices'] == 'offset':
        np.testing.assert_allclose(single, batched, atol=1e-4, rtol=0)
    delta = abs(single-batched)
    model.load_state_dict(original['model_state_dict'])
    before = predict(cfg['batch_size'])
    actual = np.array([float(r['actual_eV']) for r in test])
    table(out / 'batch_check.csv', [dict(pair_id=r['pair_id'], actual_eV=r['actual_eV'], before_eV=a,
                                         batch_eV=b, single_eV=s, absolute_change_eV=d)
                                    for r, a, b, s, d in zip(test, before, batched, single, delta, strict=True)])
    summary = dict(test_n=len(test), mean_change_eV=float(delta.mean()), max_change_eV=float(delta.max()),
                   single_mae_eV=float(abs(single - actual).mean()))
    save_json(out / 'batch_check.json', summary)
    print(folder.name, 'verified:', summary)
    comparisons = []
    for phase, pred in [('before', before), ('after', batched)]:
        err = pred - actual
        mse = np.mean(err**2)
        comparisons.append(dict(experiment=folder.name, dataset=cfg['dataset'], phase=phase, n=len(test), mae_eV=abs(err).mean(),
                                rmse_eV=mse**.5, r2=1-mse/actual.var()))
    return comparisons


def verify_suite(root):
    splits, comparisons, groups = {}, [], {}
    initial = None
    for number, (name, dataset, parent, frozen, seed) in EXPERIMENTS.items():
        folder = root / name
        if not folder.exists():
            continue
        last = load(folder / 'last.pt')
        cfg = last['config']
        if not parent:
            initial = initial or cfg['source']
            if initial != cfg['source']:
                raise ValueError('Different initial checkpoints')
        if (cfg['dataset'], cfg['frozen'], cfg['seed']) != (dataset, frozen, seed):
            raise ValueError(name)
        if splits.setdefault(dataset, last['splits']) != last['splits']:
            raise ValueError(f'Different splits: {dataset}')
        opt = last['optimizer']
        skipped = int(cfg.get('historical_tail', False) and cfg['train_batch_sizes'][-1] == 1)
        steps = cfg['epochs'] * (len(cfg['train_batch_sizes']) - skipped)
        if (len(opt['state']) != (18 if frozen else 30) or opt['param_groups'][0]['lr'] != cfg['lr']
                or any(s['step'].item() != steps for s in opt['state'].values())):
            raise ValueError(f'Optimizer mismatch: {name}')
        comparisons.extend(check(folder, root / EXPERIMENTS[parent][0] if parent else None))
        stats = json.loads((folder / 'test_metrics.json').read_text())
        history = np.genfromtxt(folder / 'history.csv', names=True, delimiter=',', ndmin=1)
        groups.setdefault(dataset, []).append(('Exp' + number, stats, history))
    out = root / 'comparison'
    table(out / 'transfer_comparison.csv', comparisons)
    for field, label in [('mae', 'MAE (eV)'), ('rmse', 'RMSE (eV)'), ('r2', 'R²'), ('loss', 'Validation loss (eV²)')]:
        fig, axes = plt.subplots(1, len(groups), figsize=(4*len(groups), 4), squeeze=False, layout='constrained')
        for ax, (dataset, rows) in zip(axes.flat, groups.items()):
            ax.set(title=dataset, ylabel=label)
            if field == 'loss':
                for exp, _, hist in rows:
                    ax.plot(hist['epoch'], hist['val_loss'], label=exp, lw=1)
                ax.set(xlabel='Epoch', yscale='log')
                ax.legend()
            else:
                bars = ax.bar([r[0] for r in rows], [r[1][field] for r in rows], color='#147a78')
                ax.bar_label(bars, fmt='%.3f', padding=3)
                ax.axhline(0, color='black', linewidth=.7)
                ax.margins(y=.17)
        filename = 'training_curves' if field == 'loss' else field + '_comparison'
        fig.savefig(out / (filename + '.png'), dpi=240)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--first-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = ROOT / args.run
    if (root / 'comparison/metrics_comparison.csv').exists():
        verify_suite(root)
        raise SystemExit(0)
    first = root / '01_alloy_vocs'
    comparisons = check(first)
    if not args.first_only:
        comparisons.extend(check(first.parent / '02_ads0929', first))
        table(first.parent / 'transfer_comparison.csv', comparisons)

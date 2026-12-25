"""Run the seven transfer experiments or a selected experiment and its prerequisites."""
import argparse
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, random_split
from tqdm import trange

STAGE = Path(__file__).resolve().parent
RESULTS = STAGE / 'Results'
sys.path[:0] = [str(STAGE / 'Data Preparation'), str(STAGE.parent / '1 Pretraining')]
from train import ROOT, AdsorptionEnergyPredictor, collate_graphs, run_epoch, save_checkpoint
from evaluate_pretraining import figures, write_csv
from adsorption_energy_prediction.data.dataset import AdsorptionDataset
from prepare_transfer_data import DEST, STAGES, expected_rows

# Historical folder labels; config.source records the actual input checkpoint.
# Folder, dataset, parent experiment, frozen tower, training seed.
EXPERIMENTS = {
    '01': ('exp01_alloy_vocs_from_oc22', 'alloy_vocs', None, None, 42),
    '02': ('exp02_ads0929_alloy_from_oc22', 'merged', None, None, 42),
    '03': ('exp03_ads0929_from_oc22', 'ads0929', None, None, 42),
    '04': ('exp04_ads0929_from_exp01', 'ads0929', '01', None, 42),
    '05': ('exp05_alloy_vocs_from_exp03', 'alloy_vocs', '03', None, 42),
    '06': ('exp06_alloy_vocs_freezecryst_from_oc22', 'alloy_vocs', None, 'crystal_net', 42),
    '07': ('exp07_ads0929_freezemol_from_exp06', 'ads0929', '06', 'molecule_net', 33),
}


class TrainingBatches(BatchSampler):
    def __iter__(self):
        batches = list(super().__iter__())
        # Fusion BatchNorm needs at least two rows, including in the last batch.
        if len(batches[-1]) == 1:
            if len(batches[-2]) == 2:
                batches[-2].extend(batches.pop())
            else:
                batches[-1].insert(0, batches[-2].pop())
        yield from batches


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def table(path, rows):
    names = list(rows[0])
    write_csv(path, names, ([row[k] for k in names] for row in rows))


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def source_path(source):
    # Saved checkpoints retain the source path used when they were trained.
    for prefix, folder in (('runs/01_pretraining/', ROOT / '1 Pretraining/Results'),
                           ('runs/02_transfer_learning/', RESULTS)):
        if source.startswith(prefix):
            return folder / source.removeprefix(prefix)
    path = ROOT / source
    if path.is_relative_to(RESULTS) and not path.exists():
        return STAGE / 'Archive' / path.relative_to(RESULTS)
    return path


def transfer_collate(config):
    return partial(collate_graphs, grouped=True) if config['neighbor_indices'] == 'offset' else collate_graphs


def evaluate(out, model, parts, device, history):
    best = load(out / 'best_model.pt')
    model.load_state_dict(best['model_state_dict'])
    folder = out / 'evaluation'
    folder.mkdir()
    results, metrics, rows = {}, {}, []
    for name, subset in parts.items():
        loader = DataLoader(subset, batch_size=best['config']['batch_size'], collate_fn=transfer_collate(best['config']))
        stats, y, p = run_epoch(model, loader, device, name, progress=False)
        if name == 'val':
            np.testing.assert_allclose(stats['loss'], best['best_val_loss'], atol=1e-6, rtol=0)
        y, p = y.numpy(), p.numpy()
        results[name] = y, p
        stats.update(pearson_r=float(np.corrcoef(y, p)[0, 1]) if p.std() else None,
                     median_ae=float(np.median(abs(p-y))), max_error=float(abs(p-y).max()),
                     mean_residual=float((p-y).mean()), std_residual=float((p-y).std()))
        metrics[name] = stats
        detail = []
        for i, a, b in zip(subset.indices, y, p, strict=True):
            item = subset.dataset.data_list[i]
            detail.append(dict(index=i, split=name, pair_id=item['pair_id'], crystal=item['crystal_cif'],
                               molecule=item['molecule_cif'], miller=str(item['miller_indices']),
                               actual_eV=a, predicted_eV=b, residual_eV=b-a, absolute_error_eV=abs(b-a)))
        table(folder / f'{name}_predictions.csv', detail)
        rows.extend(detail)
    table(folder / 'all_predictions.csv', sorted(rows, key=lambda r: r['index']))
    table(folder / 'metrics.csv', [dict(split=k, **v) for k, v in metrics.items()])
    save_json(folder / 'metrics.json', metrics)
    save_json(out / 'test_metrics.json', dict(best_epoch=best['epoch'], **metrics['test']))
    curves = {k: np.array([r[k] for r in history]) for k in history[0]}
    figures(folder / 'figures', curves, best['epoch'], results, metrics)
    print(out.name, 'best epoch:', best['epoch'], 'test:', metrics['test'], flush=True)


def transfer_dataset(name):
    base = DEST / name
    ds = AdsorptionDataset(base / 'index/adsorption_data.json', base / 'crystal_graphs', base / 'molecule_graphs')
    if ds.data_list != expected_rows(name):
        raise ValueError(f'{name}: stale index, run 2 Transfer Learning/Data Preparation/prepare_transfer_data.py')
    return ds


@torch.no_grad()
def refresh_bn(model, inputs):
    # One complete training fold, without dropout, replaces noisy small-batch statistics.
    model.eval()
    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    old = [m.momentum for m in norms]
    try:
        for m in norms:
            m.train()
            m.momentum = 1.
        model(inputs)
    finally:
        for m, value in zip(norms, old):
            m.momentum = value
        model.eval()


def stage(out, source, name, frozen, seed, ds, device, *, batch_size, epochs, lr, historical_tail=False,
          per_graph_mean=False, offset_neighbors=False, refresh_stats=False, validation_only=False):
    torch.manual_seed(seed)
    size = len(ds)
    n, v = int(.8 * size), int(.1 * size)
    subsets = random_split(ds, [n, v, size-n-v], generator=torch.Generator().manual_seed(42))
    parts = dict(zip(('train', 'val', 'test'), subsets))
    splits = {k: sub.indices for k, sub in parts.items()}
    initial = load(source)
    model = AdsorptionEnergyPredictor(dropout=.2, per_graph_mean=per_graph_mean)
    model.load_state_dict(initial['model_state_dict'])
    model.to(device)
    # As in the source experiment, freeze weights but allow running statistics to adapt.
    if frozen:
        getattr(model, frozen).requires_grad_(False)
    sampler = BatchSampler if historical_tail else TrainingBatches
    batch_sizes = [len(batch) for batch in sampler(range(n), batch_size, False)]
    config = dict(dataset=name, data_dir=(DEST / name).relative_to(ROOT).as_posix(),
                  source=source.relative_to(ROOT).as_posix(), source_epoch=initial['epoch'],
                  frozen=frozen, update_bn_stats=True, seed=seed, split_seed=42, epochs=epochs, batch_size=batch_size,
                  train_batch_sizes=batch_sizes, device=str(device), dropout=.2,
                  optimizer='Adam', lr=lr, weight_decay=1e-5, selection='mean_batch_mse',
                  neighbor_indices='offset' if offset_neighbors else 'local', scheduler=None, per_graph_mean=per_graph_mean)
    collate = transfer_collate(config)
    if refresh_stats:
        if not offset_neighbors:
            raise ValueError('Full training fold BN requires --offset-neighbors')
        config['refresh_train_bn'] = True
        inputs, _ = collate([ds[i] for i in splits['train']])
        inputs = {k: v.to(device) for k, v in inputs.items()}
    opt = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    if historical_tail:
        config['historical_tail'] = True
        train = DataLoader(parts['train'], batch_size=batch_size, shuffle=True, collate_fn=collate)
    else:
        train = DataLoader(parts['train'], batch_sampler=TrainingBatches(RandomSampler(parts['train']), batch_size, False),
                           collate_fn=collate)
    val = DataLoader(parts['val'], batch_size=batch_size, collate_fn=collate)
    next(iter(train))  # Match the historical preflight batch before training.
    if out.exists():
        if (json.loads((out / 'config.json').read_text()) != config or
                json.loads((out / 'splits.json').read_text()) != splits or (out / 'history.csv').exists()):
            raise ValueError(f'Cannot restart {out}: settings changed or history exists')
    else:
        out.mkdir()
    save_json(out / 'config.json', config)
    save_json(out / 'splits.json', splits)
    history, best = [], float('inf')
    for epoch in trange(1, config['epochs'] + 1, desc=out.name, ascii=True, mininterval=5):
        row = dict(epoch=epoch, lr=opt.param_groups[0]['lr'])
        for split, loader, optimizer in [('train', train, opt), ('val', val, None)]:
            if refresh_stats and split == 'val':
                refresh_bn(model, inputs)
            stats, _, _ = run_epoch(model, loader, device, split, optimizer, progress=False,
                                    historical_tail=historical_tail)
            row.update({f'{split}_{k}': value for k, value in stats.items()})
        history.append(row)
        if row['val_loss'] < best:
            best = row['val_loss']
            save_checkpoint(out / 'best_model.pt', dict(epoch=epoch, config=config, best_val_loss=best,
                                                        model_state_dict=model.state_dict()))
    for key, param in model.named_parameters():
        if not param.requires_grad and not torch.equal(param.cpu(), initial['model_state_dict'][key]):
            raise ValueError(f'Frozen parameter changed: {key}')
    save_checkpoint(out / 'last.pt', dict(epoch=epoch, config=config, model_state_dict=model.state_dict(),
                                         optimizer=opt.state_dict(), splits=splits, rng=torch.get_rng_state()))
    table(out / 'history.csv', history)
    if not validation_only:
        evaluate(out, model, parts, device, history)
    return out / 'best_model.pt'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pretrained', type=Path, default=Path('1 Pretraining/Results/historical_20251120_210426/best_model.pt'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--experiment', choices=['all', *EXPERIMENTS], default='all')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--historical-tail', action='store_true', help='Update BN but skip singleton optimizer steps')
    parser.add_argument('--per-graph-mean', action='store_true', help='Pool graphs one at a time as in the historical model')
    parser.add_argument('--offset-neighbors', action=argparse.BooleanOptionalAction, default=True, help='Keep neighbors inside each graph in a batch')
    parser.add_argument('--refresh-stats', action=argparse.BooleanOptionalAction, default=True, help='Refresh BatchNorm on the training fold before validation')
    args = parser.parse_args()
    if args.refresh_stats and not args.offset_neighbors:
        parser.error('--no-offset-neighbors requires --no-refresh-stats')
    if args.batch_size < 2 or args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('Expected batch size >= 2, positive epochs and a finite positive learning rate')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    torch.set_num_threads(2)
    device = torch.device(args.device)
    settings = dict(batch_size=args.batch_size, epochs=args.epochs, lr=args.lr, historical_tail=args.historical_tail,
                    per_graph_mean=args.per_graph_mean, offset_neighbors=args.offset_neighbors, refresh_stats=args.refresh_stats)
    print(torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU', settings, flush=True)
    datasets = {name: transfer_dataset(name) for name in STAGES}
    root = RESULTS / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    print('Run:', root, flush=True)
    checkpoints = {None: ROOT / args.pretrained}
    summary = []
    for number, (folder, dataset, parent, frozen, seed) in EXPERIMENTS.items():
        if args.experiment != 'all' and number not in (args.experiment, EXPERIMENTS[args.experiment][2]):
            continue
        out = root / folder
        checkpoints[number] = stage(out, checkpoints[parent], dataset, frozen, seed, datasets[dataset], device, **settings)
        stats = json.loads((out / 'test_metrics.json').read_text())
        summary.append(dict(experiment=folder, dataset=dataset, parent=parent or 'pretrained',
                            frozen=frozen or 'none', seed=seed, **stats))
        (root / 'comparison').mkdir(exist_ok=True)
        table(root / 'comparison/metrics_comparison.csv', summary)

"""Run paired full-data screening trials without evaluating the held-out test set."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import torch
from train import ROOT, RESULTS, AdsorptionDataModule, AdsorptionEnergyPredictor, run_epoch, save_checkpoint


def write_table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(folder, baseline, epochs):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 5), layout='constrained')
    ax = fig.subplots()
    rows = []
    for run in [baseline, *sorted(folder.glob('lr*_drop*'))]:
        config = json.loads((run / 'config.json').read_text())
        if config['split'] != 'grouped_seed42.json' or config.get('smoke'):
            raise ValueError(f'Incompatible run: {run}')
        with (run / 'history.csv').open(newline='') as f:
            history = list(csv.DictReader(f))[:epochs]
        label = f"B{config['batch_size']}  lr {config['lr']}  dropout {config['dropout']}"
        ax.plot([int(r['epoch']) for r in history], [float(r['val_mse']) for r in history],
                marker='o', label=label, linewidth=2.5 if run == baseline else 1.5)
        best = min(history, key=lambda row: float(row['val_mse']))
        rows.append(dict(run=run.name, seed=config['seed'], batch_size=config['batch_size'],
                         initial_lr=config['lr'], dropout=config['dropout'], epochs_run=len(history),
                         best_epoch=best['epoch'], **{k:v for k,v in best.items() if k.startswith('val_')}))
    rows.sort(key=lambda row: float(row['val_mse']))
    write_table(folder / 'comparison.csv', rows)
    ax.set(xlabel='Epoch', ylabel='Validation MSE (eV squared)', title='Grouped validation | OC20-Dense')
    ax.grid(alpha=0.2)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    fig.savefig(folder / 'comparison.png', dpi=140)
    print('Lowest validation MSE:', rows[0])


def trial(folder, data, config, epochs, patience):
    folder.mkdir()
    (folder / 'config.json').write_text(json.dumps(config, indent=2))
    torch.manual_seed(config['seed'])
    model = AdsorptionEnergyPredictor(dropout=config['dropout']).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    train, val = data.train_dataloader(), data.val_dataloader()
    history, best = [], None
    for epoch in range(1, epochs + 1):
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]['lr'])
        for name, loader, opt in [('train', train, optimizer), ('val', val, None)]:
            metrics, _, _ = run_epoch(model, loader, torch.device('cuda'),
                                      f'{folder.name} {epoch}/{epochs} {name}', opt)
            row.update({f'{name}_{k}': v for k, v in metrics.items()})
        scheduler.step()
        history.append(row)
        write_table(folder / 'history.csv', history)
        if best is None or row['val_mse'] < best['val_mse']:
            best = row
            save_checkpoint(folder / 'best_model.pt', dict(model_state_dict=model.state_dict(),
                            epoch=epoch, best_val_loss=row['val_mse'], config=config))
        print(f"{folder.name} epoch {epoch}: val MSE {row['val_mse']:.6f}, best {best['epoch']}", flush=True)
        if epoch - best['epoch'] >= patience:
            break
    return dict(trial=folder.name, batch_size=data.batch_size, initial_lr=config['lr'],
                dropout=config['dropout'], **best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--baseline', type=Path, help='Optional existing run to include in comparison.csv')
    parser.add_argument('--include-control', action='store_true', help='Also test lr=0.0003 at batch size 32')
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 2 or 52059 % args.batch_size == 1:
        parser.error('Use positive epochs/patience and avoid singleton training batches')
    data = AdsorptionDataModule(batch_size=args.batch_size, grouped=True)
    data.setup()
    split = data.split_file
    expected = json.loads(split.read_text())
    for name in ('train', 'val', 'test'):
        if getattr(data, name + '_dataset').indices != expected[name]:
            raise ValueError('Unexpected split')
    folder = RESULTS / f'tune_{datetime.now():%Y%m%d_%H%M%S_%f}'
    folder.mkdir(parents=True)
    print('Run:', folder, flush=True)
    ranking = []
    grid = [(args.batch_size, lr, p) for lr in (0.001, 0.0003) for p in (0.2, 0.3)]
    if args.include_control and args.batch_size != 32:
        grid.append((32, 0.0003, 0.2))
    for size, lr, dropout in grid:
        data.batch_size = size
        config = dict(batch_size=size, epochs=args.epochs, patience=args.patience, seed=args.seed,
                      split=split.name, optimizer='Adam', weight_decay=1e-5,
                      step_size=15, gamma=0.5, loss='MSE', lr=lr, dropout=dropout)
        suffix = '' if size == args.batch_size else f'_bs{size}'
        result = trial(folder / f'lr{lr}_drop{dropout}{suffix}', data, config, args.epochs, args.patience)
        ranking.append(result)
        ranking.sort(key=lambda r: r['val_mse'])
        write_table(folder / 'ranking.csv', ranking)
    print('Best validation result:', ranking[0])
    if args.baseline:
        compare(folder, ROOT / args.baseline, args.epochs)


if __name__ == '__main__':
    main()

"""Reproduce the historical run by default; --grouped uses corrected graph offsets and grouped splits."""
import argparse
import csv
from datetime import datetime
from itertools import islice
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
STAGE = Path(__file__).resolve().parent
RESULTS = STAGE / 'Results'
sys.path.insert(0, str(ROOT / 'Common'))
from adsorption_energy_prediction.data.dataset import AdsorptionDataModule, CudaGraphCache, collate_graphs
from adsorption_energy_prediction.models.adsorption_model import AdsorptionEnergyPredictor


def run_epoch(model, loader, device, label, optimizer=None, smoke=False, *, progress=True, historical_tail=False):
    training = optimizer is not None
    model.train(training)
    batches = 2 if smoke else len(loader)
    outputs, targets = [], []
    batch_losses, pending = [], []
    with torch.set_grad_enabled(training):
        iterator = islice(loader, batches)
        if progress:
            iterator = tqdm(iterator, total=batches, desc=label, ascii=True)
        for step, (batch, y) in enumerate(iterator, 1):
            x = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            y = y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            if historical_tail and training and step == batches and len(y) == 1:
                # The historical forward updated BN counters before fusion BN rejected the singleton.
                try:
                    model(x)
                except ValueError as exc:
                    if 'Expected more than 1 value per channel' not in str(exc):
                        raise
                    break
                raise RuntimeError('Expected singleton rejection by fusion BatchNorm')
            pred = model(x)
            if pred.shape != y.shape:
                raise ValueError('Prediction/target shape mismatch')
            loss = F.mse_loss(pred, y)
            # Transfer scalars together, preserving the original order of Python summation.
            pending.append(loss.detach())
            if len(pending) == 32 or step == batches or device.type == 'cpu' or historical_tail:
                values = torch.stack(pending).tolist()
                if not all(map(math.isfinite, values)):
                    raise FloatingPointError(f'Non-finite MSE during {label}, batches {step-len(values)+1}-{step}')
                if (loader.collate_fn is collate_graphs or isinstance(loader.collate_fn, CudaGraphCache)
                        or getattr(loader.collate_fn, 'func', None) is collate_graphs):
                    batch_losses.extend(values)
                pending.clear()
            if training:
                loss.backward()
                optimizer.step()
            targets.append(y)
            outputs.append(pred.detach())
    y = torch.cat(targets).double().cpu()
    pred = torch.cat(outputs).double().cpu()
    skipped = int(historical_tail and training and len(loader.dataset) % loader.batch_size == 1)
    if not smoke and len(y) != len(loader.dataset) - skipped:
        raise ValueError('Incomplete loader')
    error = pred - y
    mse = error.square().mean().item()
    variance = y.var(unbiased=False).item()
    metrics = dict(n=len(y), mse=mse, mae=error.abs().mean().item(), rmse=mse**0.5,
                   r2=1 - mse / variance if variance else None)
    # The historical trainer selected checkpoints by the unweighted mean of batch MSEs.
    if batch_losses:
        metrics['loss'] = sum(batch_losses) / len(batch_losses)
    return metrics, y, pred


def save_checkpoint(path, state):
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    # Windows readers can briefly hold the destination open between checkpoints.
    for attempt in range(9):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 8:
                raise
            time.sleep(min(.05 * 2**attempt, 1))


def report(folder, history):
    from matplotlib.figure import Figure
    with (folder / 'history.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    fig = Figure(figsize=(10, 7), layout='constrained')
    epochs = [row['epoch'] for row in history]
    for ax, metric in zip(fig.subplots(2, 2).flat, ('mse', 'mae', 'rmse', 'r2')):
        for split in ('train', 'val'):
            ax.plot(epochs, [row[f'{split}_{metric}'] for row in history], label=split,
                    marker='.' if len(epochs) < 10 else None)
        ax.set(xlabel='Epoch', ylabel=metric.upper())
        ax.legend()
    fig.savefig(folder / 'curves.png', dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, help='Total epochs including completed epochs')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--gpu-cache', action='store_true', help='Gather original graphs from GPU memory')
    parser.add_argument('--lr', type=float, help='Initial Adam learning rate')
    parser.add_argument('--dropout', type=float, help='Fusion dropout probability')
    parser.add_argument('--resume', type=Path, help='Existing run directory containing last.pt')
    parser.add_argument('--grouped', action='store_true', help='Use corrected indices and group-disjoint splits')
    parser.add_argument('--smoke-test', action='store_true', help='Two batches per split, no test evaluation')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    if args.gpu_cache and (args.grouped or args.device != 'cuda'):
        parser.error('--gpu-cache requires original mode and CUDA')
    epochs = args.epochs if args.epochs is not None else (1 if args.smoke_test else 200)
    if epochs < 1:
        parser.error('epochs must be positive')
    defaults = dict(batch_size=32, lr=0.001, dropout=0.2)
    if args.resume:
        folder = ROOT / args.resume
        state = torch.load(folder / 'last.pt', map_location='cpu', weights_only=True)
        defaults = state['config']
    batch_size = args.batch_size if args.batch_size is not None else defaults['batch_size']
    lr = args.lr if args.lr is not None else defaults['lr']
    dropout = args.dropout if args.dropout is not None else defaults['dropout']
    if batch_size < 2:
        parser.error('BatchNorm requires at least two training samples in every batch')
    if not math.isfinite(lr) or lr <= 0 or not 0 <= dropout < 1:
        parser.error('Expected positive finite learning rate and dropout in [0, 1)')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu for CPU training')
    print('Device:', torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU')
    torch.manual_seed(42)
    data = AdsorptionDataModule(batch_size=batch_size, grouped=args.grouped)
    data.setup()
    if len(data.train_dataset) % batch_size == 1:
        parser.error('BatchNorm cannot train on a singleton last batch')
    saved = data.split_file
    print('Mode:', 'grouped / corrected offsets' if args.grouped else 'original / random rows / local neighbor indices')
    splits = {k: getattr(data, k + '_dataset').indices for k in ('train', 'val', 'test')}
    if splits != json.loads(saved.read_text()) or sorted(sum(splits.values(), [])) != list(range(65073)):
        raise ValueError('Split mismatch: run 1 Pretraining/check_dataloader.py')
    model = AdsorptionEnergyPredictor(dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    config = dict(smoke=args.smoke_test, device=args.device, seed=42, batch_size=batch_size,
                  optimizer='Adam', lr=lr, weight_decay=1e-5, step_size=15, gamma=0.5,
                  loss='MSE', split=saved.name, dropout=dropout)
    history = []
    if not args.grouped:
        config.update(mode='original', selection='mean_batch_mse')
    best, best_epoch = float('inf'), 0
    if args.resume:
        if config != state['config'] or splits != state['splits']:
            parser.error('Run configuration or split changed; grouped checkpoints require --grouped')
        model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history = state['history']
        best, best_epoch = state['best'], state['best_epoch']
        torch.set_rng_state(state['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'])
        if epochs < len(history):
            parser.error('Total epochs cannot be less than completed epochs')
    else:
        prefix = 'smoke' if args.smoke_test else ('baseline' if args.grouped else 'original')
        folder = RESULTS / f'{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}'
        folder.mkdir(parents=True)
    print('Run:', folder, flush=True)
    (folder / 'config.json').write_text(json.dumps(dict(config, epochs=epochs), indent=2))
    if args.gpu_cache:
        data.collate = CudaGraphCache(data.train_dataset.dataset)
        print('GPU graph cache ready', flush=True)
    train_loader, val_loader = data.train_dataloader(), data.val_dataloader()
    for epoch in range(len(history) + 1, epochs + 1):
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]['lr'])
        for name, loader, opt in [('train', train_loader, optimizer), ('val', val_loader, None)]:
            metrics, _, _ = run_epoch(model, loader, device, f'{epoch}/{epochs} {name}', opt, args.smoke_test)
            row.update({f'{name}_{k}': v for k, v in metrics.items()})
        history.append(row)
        scheduler.step()
        score = row['val_mse'] if args.grouped else row['val_loss']
        if score < best:
            best, best_epoch = score, epoch
            save_checkpoint(folder / 'best_model.pt', dict(model_state_dict=model.state_dict(),
                            epoch=epoch, best_val_loss=best, config=config))
        save_checkpoint(folder / 'last.pt', dict(model_state_dict=model.state_dict(), config=config,
                        splits=splits, history=history, optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), best=best, best_epoch=best_epoch,
                        rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if device.type == 'cuda' else None))
        print(f"Epoch {epoch}: train MSE={row['train_mse']:.5f} val MSE={row['val_mse']:.5f} selection loss={score:.6f} best epoch={best_epoch}", flush=True)
        report(folder, history)
    best_state = torch.load(folder / 'best_model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(best_state['model_state_dict'])
    if args.smoke_test:
        print('Smoke test complete. Test set not evaluated.')
        return
    metrics, y, pred = run_epoch(model, data.test_dataloader(), device, 'Test')
    (folder / 'test_metrics.json').write_text(json.dumps(dict(metrics, best_epoch=best_epoch), indent=2))
    with (folder / 'test_predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['index', 'actual_eV', 'predicted_eV'])
        writer.writerows(zip(splits['test'], y.tolist(), pred.tolist(), strict=True))
    print('Test:', metrics)


if __name__ == '__main__':
    main()

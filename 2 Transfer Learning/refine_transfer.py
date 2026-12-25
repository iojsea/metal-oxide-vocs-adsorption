"""Select second-stage learning rates using the validation fold, then evaluate once."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from transfer_learning import (ROOT, EXPERIMENTS, AdsorptionEnergyPredictor, evaluate,
                               load, source_path, stage, table, transfer_dataset)
from check_transfer import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    root = ROOT / args.run
    out = root / datetime.now().strftime('refine_%Y%m%d_%H%M%S')
    out.mkdir()
    print(out, flush=True)
    device = torch.device('cuda')
    torch.set_num_threads(2)
    selections = []
    for i in ('04', '05'):
        folder, dataset, parent, frozen, seed = EXPERIMENTS[i]
        parent_dir = root / EXPERIMENTS[parent][0]
        ds = transfer_dataset(dataset)
        trials = [root / folder]
        for lr in (.0001, .0003, .0006):
            trial = out / f'exp{i}_{lr}'
            stage(trial, parent_dir / 'best_model.pt', dataset, frozen, seed, ds, device,
                  batch_size=8, epochs=200, lr=lr, offset_neighbors=True, refresh_stats=True,
                  validation_only=True)
            trials.append(trial)
        rows = []
        for trial in trials:
            state = load(trial / 'best_model.pt')
            if (source_path(state['config']['source']) != parent_dir / 'best_model.pt' or
                    (trial / 'splits.json').read_text() != (root / folder / 'splits.json').read_text()):
                raise ValueError('Source or split changed')
            rows.append(dict(lr=state['config']['lr'], epoch=state['epoch'], val_loss=state['best_val_loss']))
        table(out / f'exp{i}_trials.csv', rows)
        idx = min(range(len(rows)), key=lambda j: rows[j]['val_loss'])
        selected = trials[idx]
        if idx:
            parts = {k: Subset(ds, ids) for k, ids in json.loads((selected / 'splits.json').read_text()).items()}
            history = np.genfromtxt(selected / 'history.csv', delimiter=',', names=True)
            records = [{k: r[k] for k in history.dtype.names} for r in history]
            evaluate(selected, AdsorptionEnergyPredictor().to(device), parts, device, records)
            check(selected, parent_dir)
        metrics = json.loads((selected / 'test_metrics.json').read_text())
        selections.append(dict(experiment=i, path=selected.relative_to(ROOT).as_posix(), **rows[idx],
                               r2=metrics['r2'], mae=metrics['mae'], rmse=metrics['rmse']))
        table(out / 'selected.csv', selections)
        print(selections[-1], flush=True)


if __name__ == '__main__':
    main()

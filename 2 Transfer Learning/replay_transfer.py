"""Compare historical transfer checkpoints on archived and current inputs."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from transfer_learning import (ROOT, EXPERIMENTS, AdsorptionEnergyPredictor,
                               collate_graphs, run_epoch, table, transfer_dataset)
from adsorption_energy_prediction.data.dataset import load_graph


def archived_data(folder):
    rows = json.loads((folder / 'adsorption_data.json').read_text(encoding='utf-8-sig'))['data']
    samples = []
    for row in rows:
        surface = [int(row['miller_' + k]) for k in 'hkl']
        x = {'surface_features': torch.tensor(surface, dtype=torch.float32)}
        for kind in ('crystal', 'molecule'):
            graph = load_graph(folder / (kind + '_graphs') / (str(row[kind + '_name']) + '.pt'))
            for field in ('atom_fea', 'nbr_fea', 'nbr_fea_idx'):
                x[kind + '_' + field] = graph[field]
        samples.append((x, torch.tensor(float(row['adsorption_energy']), dtype=torch.float32)))
    return samples


def split(ds):
    n, v = int(.8 * len(ds)), int(.1 * len(ds))
    return random_split(ds, [n, v, len(ds)-n-v], generator=torch.Generator().manual_seed(42))


def checkpoint(path):
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype,
                                           type(np.dtype('float64')), type(np.dtype('float32'))]):
        return torch.load(path, weights_only=True, map_location='cpu')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    out = ROOT / '2 Transfer Learning/Results' / datetime.now().strftime('replay_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out, flush=True)
    results = []
    for number, (_, name, *_) in EXPERIMENTS.items():
        folder = args.archive / ('new_data' if number == '01' else f'new_data_01{int(number)+3:02d}')
        base = folder / 'transfer_learning_results'
        ref = json.loads((base / 'test_results.json').read_text(encoding='utf-8'))
        state = checkpoint(base / 'best_model.pt')
        model = AdsorptionEnergyPredictor(dropout=.2)
        model.load_state_dict(state['model_state_dict'])
        model.to(device)
        for label, ds in [('archive', archived_data(folder / 'prepared_data')),
                          ('current', transfer_dataset(name))]:
            test = split(ds)[2]
            loader = DataLoader(test, batch_size=8, collate_fn=collate_graphs)
            stats, y, p = run_epoch(model, loader, device, 'test', progress=False)
            delta = max(abs(stats[k]-ref[k]) for k in ('mae', 'rmse', 'r2', 'loss'))
            row = dict(experiment=number, inputs=label, device=args.device, source=str(base),
                       epoch=state['epoch'], saved_lr=state['optimizer_state_dict']['param_groups'][0]['lr'],
                       **stats, **{'original_'+k: v for k, v in ref.items()}, max_delta=delta, match=delta <= 1e-5)
            results.append(row)
            print(number, label, stats['r2'], delta, flush=True)
            table(out / f'exp{number}_{label}.csv', [dict(index=i, actual=a, predicted=b)
                  for i, a, b in zip(test.indices, y.tolist(), p.tolist(), strict=True)])
    table(out / 'comparison.csv', results)
    if not all(r['match'] for r in results if r['inputs'] == 'archive'):
        raise ValueError('Archived test results differ; see comparison.csv')


if __name__ == '__main__':
    main()

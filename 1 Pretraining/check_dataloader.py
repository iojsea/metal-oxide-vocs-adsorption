"""Verify all split rows and graph boundaries without training a model."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import sys

import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Common'))
from adsorption_energy_prediction.data.dataset import AdsorptionDataModule, KINDS, input_key


def check_isolation(dataset, splits):
    frame = pd.read_csv(ROOT / '0 Data/1 Raw Data/OC20 Dense/pairs/adsorption_data.csv')
    valid = frame.loc[frame.energy_found]
    if len(valid) != len(dataset):
        raise ValueError('CSV and JSON counts differ')
    systems = valid.system_id.tolist()
    keys = []
    for i, row in enumerate(valid.itertuples()):
        key = input_key(dataset.data_list[i])
        label = key[1].split('_', 2)[2].replace('star', '*')
        miller = tuple(map(int, row.miller_idx.strip('() ').split(',')))
        if (key[0], label, key[2]) != (row.mpid, row.adsorbate, miller):
            raise ValueError(f'CSV and JSON input mismatch at row {i}')
        keys.append(key)
    for field, values in [('system_id', systems), ('model input', keys)]:
        groups = {name: {values[i] for i in rows} for name, rows in splits.items()}
        for a, b in combinations(groups, 2):
            if groups[a] & groups[b]:
                raise ValueError(f'{field} overlap between {a} and {b}')
        print(field, {name: len(items) for name, items in groups.items()}, 'overlap: 0')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grouped', action='store_true')
    module = AdsorptionDataModule(grouped=parser.parse_args().grouped)
    module.setup()
    splits = {}
    for name, loader in [('train', module.train_dataloader()), ('val', module.val_dataloader()),
                         ('test', module.test_dataloader())]:
        splits[name] = loader.dataset.indices
        count = 0
        for features, labels in tqdm(loader, desc=name, ascii=True, mininterval=2):
            if not torch.isfinite(labels).all() or features['surface_features'].shape != (len(labels), 3):
                raise ValueError('Invalid labels or surface features')
            for kind in KINDS:
                lengths = features[kind + '_lengths']
                idx = features[kind + '_nbr_fea_idx']
                bounds = lengths.cumsum(0)
                if len(lengths) != len(labels) or lengths.min() < 1 or bounds[-1] != len(idx):
                    raise ValueError(f'Invalid {kind} batch size')
                owners = torch.bucketize(torch.arange(len(idx)), bounds, right=True)
                if not module.grouped:
                    if (idx < 0).any() or (idx >= lengths[owners, None]).any():
                        raise ValueError(f'Invalid local {kind} indices')
                elif not torch.equal(owners[idx], owners[:, None].expand_as(idx)):
                    raise ValueError(f'Cross-sample {kind} edges')
            count += len(labels)
        if count != len(splits[name]):
            raise ValueError(f'Incomplete {name} loader')
        print(f'{name}: {count} samples, {len(loader)} batches')

    dataset = module.train_dataset.dataset
    if sorted(i for rows in splits.values() for i in rows) != list(range(len(dataset))):
        raise ValueError('Missing or duplicated row indices')
    if module.grouped:
        check_isolation(dataset, splits)
    samples = [dataset[0], dataset[1]]
    fixed, _ = module.collate(samples)
    for kind in KINDS:
        key = kind + '_nbr_fea_idx'
        n = len(samples[0][0][key])
        local = samples[1][0][key]
        if not torch.equal(fixed[key][n:], local + n if module.grouped else local):
            raise ValueError('Invalid neighbor offset')

    target = module.split_file
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if json.loads(target.read_text(encoding='utf-8')) != splits:
            raise ValueError(f'Existing split differs: {target}')
    else:
        with target.open('x', encoding='utf-8') as f:
            json.dump(splits, f)
    print('Verified:', target)


if __name__ == '__main__':
    main()

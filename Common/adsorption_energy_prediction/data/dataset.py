"""Load precomputed crystal and molecule graphs for paired adsorption samples."""
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split

ROOT = Path(__file__).resolve().parents[3]
KINDS = ('crystal', 'molecule')


@lru_cache(maxsize=1024)
def load_graph(path):
    graph = torch.load(path, map_location='cpu', weights_only=True)
    n = graph['num_atoms']
    idx = graph['nbr_fea_idx']
    if (n < 1 or graph['atom_fea'].shape != (n, 92) or graph['nbr_fea'].shape != (n, 12, 41)
            or idx.shape != (n, 12) or idx.dtype != torch.long or idx.min() < 0 or idx.max() >= n):
        raise ValueError(f'Invalid graph: {path}')
    return graph


class AdsorptionDataset(Dataset):
    def __init__(self, data_file='0 Data/4 Processed Data/OC20 Dense/index/adsorption_data.json',
                 crystal_graph_dir='0 Data/4 Processed Data/OC20 Dense/crystal_graphs',
                 molecule_graph_dir='0 Data/4 Processed Data/OC20 Dense/molecule_graphs'):
        self.data_list = json.loads((ROOT / data_file).read_text(encoding='utf-8'))
        self.folders = {'crystal': ROOT / crystal_graph_dir, 'molecule': ROOT / molecule_graph_dir}
        # Configurations share input tensors, never targets. Collation creates fresh batches.
        self._inputs = [(r['crystal_cif'], r['molecule_cif'], tuple(r['miller_indices']))
                        for r in self.data_list]
        self._labels = torch.tensor([r['adsorption_energy'] for r in self.data_list], dtype=torch.float32)
        self._features = {}

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        key = self._inputs[index]
        if key not in self._features:
            features = {'surface_features': torch.tensor(key[2], dtype=torch.float32)}
            for kind, path in zip(KINDS, key[:2]):
                graph = load_graph(self.folders[kind] / (Path(path).stem + '.pt'))
                for field in ('atom_fea', 'nbr_fea', 'nbr_fea_idx'):
                    features[f'{kind}_{field}'] = graph[field]
            self._features[key] = features
        return self._features[key], self._labels[index]


def collate_graphs(batch, *, grouped=False):
    samples, labels = zip(*batch)
    features = {'surface_features': torch.stack([s['surface_features'] for s in samples])}
    for kind in KINDS:
        for field in ('atom_fea', 'nbr_fea'):
            key = f'{kind}_{field}'
            features[key] = torch.cat([s[key] for s in samples])
        lengths, neighbors = [], []
        offset = 0
        for sample in samples:
            local = sample[kind + '_nbr_fea_idx']
            lengths.append(len(local))
            # Historic batches kept local indices, allowing cross-sample lookups.
            neighbors.append(local + offset if grouped else local)
            offset += len(local)
        features[kind + '_lengths'] = torch.tensor(lengths, dtype=torch.long)
        features[kind + '_nbr_fea_idx'] = torch.cat(neighbors)
    return features, torch.stack(labels)


def input_key(row):
    return (Path(row['crystal_cif']).stem, Path(row['molecule_cif']).stem,
            tuple(row['miller_indices']))


def grouped_split(dataset):
    groups = defaultdict(list)
    for i, row in enumerate(dataset.data_list):
        groups[input_key(row)].append(i)
    if len(groups) < 3:
        raise ValueError('Need at least three distinct input groups')
    keys = sorted(groups)
    order = torch.randperm(len(keys), generator=torch.Generator().manual_seed(42))
    blocks = [groups[keys[i]] for i in order.tolist()]
    # Choose the nearest whole-group boundaries to 80% and 90% of all rows.
    ends = list(accumulate(map(len, blocks)))
    first = min(range(len(ends) - 2), key=lambda i: abs(ends[i] - len(dataset) * 0.8))
    second = min(range(first + 1, len(ends) - 1), key=lambda i: abs(ends[i] - len(dataset) * 0.9))
    rows = [i for block in blocks for i in block]
    a, b = ends[first], ends[second]
    return tuple(Subset(dataset, part) for part in (rows[:a], rows[a:b], rows[b:]))


def collate_grouped(batch):
    return collate_graphs(batch, grouped=True)


class CudaGraphCache:
    """Store one copy per graph; gather atoms in shuffled sample order."""
    def __init__(self, dataset):
        self.labels = dataset._labels.cuda()
        self.surface = torch.tensor([key[2] for key in dataset._inputs], dtype=torch.float32).cuda()
        self.tables = {}
        for column, kind in enumerate(KINDS):
            paths = [key[column] for key in dataset._inputs]
            graphs = {p: load_graph(dataset.folders[kind] / (Path(p).stem + '.pt'))
                      for p in dict.fromkeys(paths)}
            spans = {}
            start = 0
            for path, graph in graphs.items():
                n = len(graph['atom_fea'])
                spans[path] = (start, n)
                start += n
            fields = {kind + '_' + field: torch.cat([g[field] for g in graphs.values()]).cuda()
                      for field in ('atom_fea', 'nbr_fea', 'nbr_fea_idx')}
            self.tables[kind] = np.asarray([spans[p] for p in paths], dtype=np.int64), fields

    def __call__(self, rows):
        indices = [np.asarray(rows, dtype=np.int64)]
        for spans, _ in self.tables.values():
            starts, lengths = spans[rows].T
            ends = lengths.cumsum()
            # Translate contiguous batch positions to atom positions in the cache.
            atoms = np.arange(ends[-1]) + np.repeat(starts + lengths - ends, lengths)
            indices.extend((lengths, atoms))
        packed = torch.from_numpy(np.concatenate(indices)).cuda(non_blocking=True)
        parts = iter(packed.split([len(i) for i in indices]))
        ids = next(parts)
        x = {'surface_features': self.surface.index_select(0, ids)}
        for kind, (_, fields) in self.tables.items():
            x[kind + '_lengths'] = next(parts)
            atoms = next(parts)
            for key, table in fields.items():
                x[key] = table.index_select(0, atoms)
        return x, self.labels.index_select(0, ids)


class AdsorptionDataModule:
    def __init__(self, batch_size=32, num_workers=0, *, grouped=False):
        self.grouped = grouped
        self.collate = collate_grouped if grouped else collate_graphs
        self.split_file = ROOT / '1 Pretraining/Data/splits' / ('grouped_seed42.json' if grouped else 'seed42.json')
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self):
        dataset = AdsorptionDataset()
        if self.grouped:
            parts = grouped_split(dataset)
        else:
            train, val = int(0.8 * len(dataset)), int(0.1 * len(dataset))
            parts = random_split(dataset, [train, val, len(dataset) - train - val],
                                 generator=torch.Generator().manual_seed(42))
        self.train_dataset, self.val_dataset, self.test_dataset = parts

    def _loader(self, subset, shuffle=False):
        if isinstance(self.collate, CudaGraphCache):
            return DataLoader(subset.indices, batch_size=self.batch_size, shuffle=shuffle,
                              collate_fn=self.collate)
        return DataLoader(subset, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=self.num_workers, pin_memory=torch.cuda.is_available(),
                          collate_fn=self.collate)

    def train_dataloader(self):
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_dataset)

    def test_dataloader(self):
        return self._loader(self.test_dataset)

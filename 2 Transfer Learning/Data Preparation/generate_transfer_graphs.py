"""Build both transfer graph sets from the prepared CIF files and validate every pair."""
import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

from prepare_transfer_data import DEST, ROOT, STAGES, SOURCES
sys.path.insert(0, str(ROOT / '0 Data/3 Feature Engineering'))
from generate_graphs import generate
from adsorption_energy_prediction.data.dataset import AdsorptionDataset, collate_graphs
from adsorption_energy_prediction.features.graphs import transfer_molecule_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, help='Optional historical project root')
    args = parser.parse_args()
    sizes = {'alloy_vocs': (20, 6), 'ads0929': (8, 9), 'merged': (28, 15)}
    for name, expected in STAGES.items():
        base = DEST / name
        index = base / 'index/adsorption_data.json'
        reference = args.reference / SOURCES[name] / 'prepared_data' if args.reference else None
        print(name, flush=True)
        dataset = AdsorptionDataset(index, base / 'crystal_graphs', base / 'molecule_graphs')
        if len(dataset) != expected or len({r['pair_id'] for r in dataset.data_list}) != expected:
            raise ValueError(f'{name}: missing or duplicate pairs')
        generate(index, base, sizes[name], reference, transfer_molecule_graph)
        for x, y in DataLoader(dataset, batch_size=8, collate_fn=collate_graphs):
            if x['surface_features'].shape != (len(y), 3) or not all(
                    torch.isfinite(t).all() for t in [*x.values(), y]):
                raise ValueError(f'{name}: invalid features or labels')
        print(f'{len(dataset)} pairs verified')


if __name__ == '__main__':
    main()

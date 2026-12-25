"""Precompute graphs for the unique CIFs in the prepared OC20-Dense index."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Common'))
from adsorption_energy_prediction.features.graphs import crystal_graph, molecule_graph

INDEX = ROOT / '0 Data/4 Processed Data/OC20 Dense/index/adsorption_data.json'
OUTPUT = ROOT / '0 Data/4 Processed Data/OC20 Dense'


def differences(graph, path):
    other = torch.load(path, map_location='cpu', weights_only=True)
    if graph.keys() != other.keys():
        return ['keys']
    return [key for key, value in graph.items() if not (
        value == other[key] if key == 'num_atoms' else
        value.dtype == other[key].dtype and torch.equal(value, other[key]))]


def save_graph(graph, dest):
    if not dest.exists():
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            torch.save(graph, temp)
            temp.rename(dest)
        finally:
            temp.unlink(missing_ok=True)
    mismatch = differences(graph, dest)
    if mismatch:
        raise ValueError(f'Graph conflict: {dest} {mismatch}; existing file not overwritten')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, help='Old data directory containing both graph folders')
    args = parser.parse_args()
    generate(INDEX, OUTPUT, (833, 74), args.reference)


def generate(index, output, counts, reference=None, molecule_converter=molecule_graph):
    records = json.loads(index.read_text(encoding='utf-8'))
    failures = {}
    for kind, convert, expected in [('crystal', crystal_graph, counts[0]), ('molecule', molecule_converter, counts[1])]:
        folder = kind + '_graphs'
        paths = sorted({ROOT / r[kind + '_cif'] for r in records})
        names = {p.with_suffix('.pt').name for p in paths}
        if len(paths) != expected or len(names) != expected:
            raise ValueError(f'Expected {expected} unique {kind} structures, got {len(paths)}')
        out = output / folder
        out.mkdir(parents=True, exist_ok=True)
        if reference:
            ref = ROOT / reference / folder
            if {p.name for p in ref.glob('*.pt')} != names:
                raise ValueError(f'Reference filename mismatch: {ref}')
        for path in tqdm(paths, desc=folder, ascii=True, mininterval=1):
            dest = out / path.with_suffix('.pt').name
            graph = convert(path)
            if reference:
                mismatch = differences(graph, ref / dest.name)
                if mismatch:
                    failures[f'{folder}/{dest.name}'] = mismatch
                    continue
            save_graph(graph, dest)
        if not failures:
            print(f'{folder}: {len(paths)} files verified on disk', flush=True)
    if failures:
        print(Counter(k for fields in failures.values() for k in fields))
        print(list(failures.items())[:10])
        raise SystemExit(f'{len(failures)} graphs differ from reference')
    if reference:
        print('All graphs match the reference exactly.')


if __name__ == '__main__':
    main()

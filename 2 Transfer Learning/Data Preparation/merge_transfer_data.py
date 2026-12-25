"""Assemble Exp02 in historical order from the two prepared transfer datasets."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys

import torch
from torch.utils.data import DataLoader

from prepare_transfer_data import DEST, RAW, ROOT, local_rows
sys.path.insert(0, str(ROOT / '0 Data/3 Feature Engineering'))
from generate_graphs import differences
from adsorption_energy_prediction.data.dataset import AdsorptionDataset, collate_graphs, load_graph


def merge(reference=None):
    out = DEST / 'merged'
    files, rows, seen = {}, [], set()
    merged = {r['pair_id']: r for r in local_rows('merged')}
    for name in ('alloy_vocs', 'ads0929'):
        base = DEST / name
        records = json.loads((base / 'index/adsorption_data.json').read_text(encoding='utf-8'))
        if records != local_rows(name):
            raise ValueError(f'{name}: stale index, run prepare_transfer_data.py')
        for row in records:
            key = row['pair_id']
            crystal = Path(row['crystal_cif']).stem
            molecule = Path(row['molecule_cif']).stem.split('-')[0]
            if key in seen or key != f'{crystal}-{molecule}' or not math.isfinite(row['adsorption_energy']):
                raise ValueError(f'Invalid or duplicate pair: {key}')
            seen.add(key)
            original = merged[key]
            if original['adsorption_energy'] != row['adsorption_energy']:
                raise ValueError(f'{key}: merged label mismatch')
            if row['miller_indices'] != original['miller_indices']:
                raise ValueError(f'{key}: merged surface mismatch')
            for kind in ('crystal', 'molecule'):
                cif = ROOT / row[kind + '_cif']
                if cif.parent != RAW / name / (kind + 's') or cif.suffix != '.cif':
                    raise ValueError(cif)
                graph = base / (kind + '_graphs') / cif.with_suffix('.pt').name
                merged_cif = RAW / 'merged' / cif.relative_to(RAW / name)
                for src, target in ((cif, merged_cif), (graph, out / graph.relative_to(base))):
                    if files.setdefault(target, src) != src or not src.is_file() or not src.stat().st_size:
                        raise ValueError(f'Missing or conflicting file: {src}')
                row[kind + '_cif'] = merged_cif.relative_to(ROOT).as_posix()
            rows.append(dict(row, source_dataset=name))

    if reference:
        old = json.loads((reference / 'adsorption_data.json').read_text(encoding='utf-8'))['data']
        for row, ref in zip(rows, old, strict=True):
            if (Path(row['crystal_cif']).stem != ref['crystal_name'] or
                    Path(row['molecule_cif']).stem != ref['molecule_name'] or
                    row['miller_indices'] != [int(ref['miller_' + k]) for k in 'hkl'] or
                    row['adsorption_energy'] != ref['adsorption_energy']):
                raise ValueError(f"Exp02 mismatch: {row['pair_id']}")
    for kind, expected in [('crystal', 28), ('molecule', 15)]:
        for folder in (RAW / 'merged' / (kind + 's'), out / (kind + '_graphs')):
            targets = {p for p in files if p.parent == folder}
            if len(targets) != expected or set(folder.glob('*')) - targets:
                raise ValueError(f'Unexpected files in {folder}')
    for target, src in files.items():
        if target.exists() and target.read_bytes() != src.read_bytes():
            raise FileExistsError(target)
        if src.suffix == '.pt':
            graph = load_graph(src)
            if reference and differences(graph, reference / target.relative_to(out)):
                raise ValueError(f'Exp02 graph mismatch: {src}')
    index = out / 'index/adsorption_data.json'
    if index.exists() and json.loads(index.read_text(encoding='utf-8')) != rows:
        raise FileExistsError(index)
    for target, src in files.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(src, target)
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    with index.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ds = AdsorptionDataset(index, out / 'crystal_graphs', out / 'molecule_graphs')
    total = 0
    for features, labels in DataLoader(ds, batch_size=8, collate_fn=collate_graphs):
        if not all(torch.isfinite(t).all() for t in [*features.values(), labels]):
            raise ValueError('Non-finite graph features or labels')
        total += len(labels)
    print(f'{total} pairs verified; 28 crystal graphs, 15 molecule graphs. Exp02 checked: {bool(reference)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, help='Optional Exp02 prepared_data directory')
    merge(parser.parse_args().reference)

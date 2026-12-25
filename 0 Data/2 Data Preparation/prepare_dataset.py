"""Build the four-field OC20-Dense sample index in original CSV order."""
import argparse
import json
import math
from pathlib import Path
import tempfile

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / '0 Data/1 Raw Data/OC20 Dense'
OUTPUT = ROOT / '0 Data/4 Processed Data/OC20 Dense/index/adsorption_data.json'


def build_index():
    crystals = {p.stem: p.relative_to(ROOT).as_posix()
                for p in (RAW / 'crystals').glob('*.cif') if p.is_file()}
    molecules = {}
    for path in (RAW / 'molecules').glob('ads_*_*.cif'):
        if not path.is_file():
            continue
        label = path.stem.split('_', 2)[2].replace('star', '*')
        if label in molecules:
            raise ValueError(f'Ambiguous molecule: {label}')
        molecules[label] = path.relative_to(ROOT).as_posix()

    # Use the original pandas float parser to match the legacy JSON exactly.
    frame = pd.read_csv(RAW / 'pairs/adsorption_data.csv')
    if frame.energy_found.dtype != bool:
        raise ValueError('Expected boolean energy_found flags')
    valid = frame.loc[frame.energy_found]
    print(f'Rows: {len(frame)}; retained: {len(valid)}; excluded: {len(frame)-len(valid)}')
    if (len(frame), len(valid)) != (85658, 65073):
        raise ValueError('Unexpected OC20-Dense sample counts; check acquisition')

    records = []
    for row in tqdm(valid.itertuples(), total=len(valid), desc='Build index', ascii=True):
        label = row.adsorbate
        if label not in molecules and len(label) == 1 and label.isalpha():
            label = '*' + label
        if row.mpid not in crystals or label not in molecules:
            raise ValueError(f'Missing CIF for pair {row.pair_id}: {row.mpid}, {label}')
        indices = [int(x) for x in row.miller_idx.strip('() ').split(',')]
        if len(indices) != 3 or not math.isfinite(row.adsorption_energy):
            raise ValueError(f'Invalid indices or energy for pair {row.pair_id}')
        records.append({
            'crystal_cif': crystals[row.mpid],
            'molecule_cif': molecules[label],
            'miller_indices': indices,
            'adsorption_energy': row.adsorption_energy,
        })
    return records


def verify(records, reference):
    with reference.open(encoding='utf-8-sig') as f:
        original = json.load(f)
    if len(original) != len(records):
        raise ValueError(f'Reference contains {len(original)} rows; expected {len(records)}')
    for i, old in enumerate(tqdm(original, desc='Verify index', ascii=True)):
        for key in ('crystal_cif', 'molecule_cif'):
            path = old[key].replace('\\', '/')
            if path.startswith('../../data/'):
                old[key] = '0 Data/1 Raw Data/OC20 Dense/' + path.removeprefix('../../data/')
        if old != records[i]:
            raise ValueError(f'Mismatch at index {i}: {old} != {records[i]}')
    print(f'All {len(records)} records match after path conversion.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, help='Legacy adsorption_data.json for verification')
    args = parser.parse_args()
    records = build_index()
    if args.reference:
        verify(records, ROOT / args.reference)
    if OUTPUT.exists():
        verify(records, OUTPUT)
        print('Already up to date:', OUTPUT)
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # Inherit the index directory's Windows ACL, not a private temp directory's ACL.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=OUTPUT.parent,
                                     suffix='.tmp', delete=False) as f:
        staged = Path(f.name)
    try:
        with staged.open('w', encoding='utf-8') as f:
            json.dump(records, f, indent=2, allow_nan=False)
        staged.rename(OUTPUT)
    finally:
        staged.unlink(missing_ok=True)
    print('Saved:', OUTPUT)


if __name__ == '__main__':
    main()

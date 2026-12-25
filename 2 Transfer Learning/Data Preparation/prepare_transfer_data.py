"""Build indices from each local workbook, surface metadata and CIF collection."""
import argparse
import json
import math
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / '2 Transfer Learning/Data/Raw'
DEST = ROOT / '2 Transfer Learning/Data/Processed'
STAGES = {'alloy_vocs': 120, 'ads0929': 72, 'merged': 192}
SOURCES = {'alloy_vocs': 'new_data', 'ads0929': 'new_data_0107', 'merged': 'new_data_0105'}
EXP04 = {'21': '100', '22': '110', '23': '111', '24': '100',
         '25': '111', '26': '110', '27': '100', '28': '110'}


def local_rows(name):
    dest = RAW / name
    src = dest / 'source'
    book, = src.glob('VOCs*.xlsx')
    workbook = load_workbook(book, read_only=True, data_only=True)
    labels = {}
    try:
        for row in workbook.active.iter_rows(min_row=2, values_only=True):
            if all(v is None for v in row[:5]):
                continue
            key, energy = row[0], row[4]
            if not key or key in labels or not isinstance(energy, (int, float)) or not math.isfinite(energy):
                raise ValueError(f'{book}: invalid or duplicate row {row[:5]}')
            labels[key] = energy
    finally:
        workbook.close()

    # Preserve historical order and Miller indices, never the old machine's absolute paths.
    reference = json.loads((src / 'adsorption_data.json').read_text(encoding='utf-8'))['data']
    records, unknown = [], set()
    for item in reference:
        c, m = item['crystal_name'], item['molecule_name']
        if not c.isdigit() or Path(m).name != m or not m.partition('-')[0].isdigit():
            raise ValueError((c, m))
        key = c + '-' + m.partition('-')[0]
        energy = labels.pop(key)
        if not math.isclose(energy, item['adsorption_energy'], rel_tol=0, abs_tol=1e-8):
            raise ValueError(f'{name}: energy mismatch for {key}')
        miller = [int(item['miller_' + axis]) for axis in 'hkl']
        if name == 'ads0929' or (name == 'merged' and c in EXP04):
            if c not in EXP04 or miller != list(map(int, EXP04[c])):
                raise ValueError(f'{name}: {key} does not match Exp04 Miller indices')
        if not any(miller):
            unknown.add(c)
        crystal = dest / 'crystals' / (c + '.cif')
        molecule = dest / 'molecules' / (m + '.cif')
        for path in (crystal, molecule):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
        records.append(dict(pair_id=key, crystal_cif=crystal.relative_to(ROOT).as_posix(),
                            molecule_cif=molecule.relative_to(ROOT).as_posix(),
                            miller_indices=miller, adsorption_energy=energy))
    if labels or len(records) != STAGES[name]:
        raise ValueError(f'{name}: incomplete match, unmatched keys: {list(labels)}')
    print(f'{name}: {len(records)} labels matched; zero Miller IDs: {sorted(unknown)}')
    return records


def expected_rows(name):
    records = local_rows(name)
    if name == 'merged':
        origins = []
        for dataset in ('alloy_vocs', 'ads0929'):
            for item in local_rows(dataset):
                origins.append((dataset, item))
        for row, (dataset, item) in zip(records, origins, strict=True):
            if (any(row[k] != item[k] for k in ('pair_id', 'miller_indices', 'adsorption_energy'))
                    or any(Path(row[k]).name != Path(item[k]).name for k in ('crystal_cif', 'molecule_cif'))):
                raise ValueError(f"Merged data mismatch: {row['pair_id']}")
            row['source_dataset'] = dataset
    return records


def prepare(name):
    records = expected_rows(name)
    index = DEST / name / 'index/adsorption_data.json'
    content = json.dumps(records, indent=2) + '\n'
    index.parent.mkdir(parents=True, exist_ok=True)
    if not index.exists() or index.read_text(encoding='utf-8') != content:
        index.write_text(content, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=STAGES)
    dataset = parser.parse_args().dataset
    for name in ([dataset] if dataset else STAGES):
        prepare(name)

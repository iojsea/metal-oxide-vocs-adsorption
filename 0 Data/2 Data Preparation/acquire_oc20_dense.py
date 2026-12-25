"""Rebuild the raw CIF libraries and OC20-Dense pairs, without training."""
import argparse
import base64
import json
from collections import defaultdict
import csv
import hashlib
import io
from pathlib import Path
import pickle
import re
from itertools import zip_longest
import tarfile
import tempfile
from urllib.request import urlopen

import numpy as np
from ase import Atoms
from ase.io import write
from tqdm import tqdm

ACQUISITION = '0 Data/1 Raw Data/OC20 Dense'

BASE = 'https://dl.fbaipublicfiles.com/opencatalystproject/data/'
SOURCES = {
    'bulks.pkl': ('input_generation/bulk_db_flat_2021sep20.pkl',
                  '962a4eb9ed7283111493ab2b3da526b90f2b9a60ba6a2cd12e8ea0fbec829181'),
    'adsorbates.pkl': ('https://api.github.com/repos/facebookresearch/fairchem/git/blobs/84c9b70b520049087b4e296d4fe74e4fdec2b2f4',
                       'd5391e68b10b714206be1b22a57d2007433a6898fac1407104c101dfba1beaa3'),
    'oc20_dense_mappings.tar.gz': ('adsorbml/oc20_dense_mappings.tar.gz',
                                   '8526f0a6441910790bed2369d0447c024420b902f804617853cad73725fda658'),
}


def download(url, name):
    data = bytearray()
    with urlopen(url, timeout=120) as response:
        size = response.headers.get('Content-Length')
        total = int(size) if size else None
        with tqdm(total=total, desc=f'Download {name}', unit='B', unit_scale=True,
                  unit_divisor=1024, ascii=True, dynamic_ncols=True) as bar:
            while chunk := response.read(64 * 1024):
                if len(data) + len(chunk) > 50_000_000:
                    raise ValueError(f'Oversized download: {name}')
                data.extend(chunk)
                bar.update(len(chunk))
        if total is not None and len(data) != total:
            raise IOError(f'Incomplete download: {name}')
    return bytes(data)


def source(cache, name):
    url, digest = SOURCES[name]
    path = cache / name
    if path.exists():
        data = path.read_bytes()
    else:
        url = url if url.startswith('https:') else BASE + url
        data = download(url, name)
        if name == 'adsorbates.pkl':
            data = base64.b64decode(json.loads(data)['content'])
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected SHA256 for {path}; check source or cache')
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    else:
        print(f'Cached and verified: {name}', flush=True)
    return io.BytesIO(data)


class Record:
    """Inert holder for serialized ASE state."""


class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ('ase.atoms', 'Atoms'): Record, ('ase.cell', 'Cell'): Record,
            ('ase.calculators.singlepoint', 'SinglePointCalculator'): Record,
            ('ase.calculators.calculator', 'Parameters'): dict,
            ('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype,
            ('numpy.core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
            ('numpy.core.multiarray', 'scalar'): np.core.multiarray.scalar,
            ('collections', 'defaultdict'): defaultdict, ('builtins', 'list'): list,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f'Unsupported type: {module}.{name}')
        return allowed[module, name]


def tables(cache):
    with tarfile.open(fileobj=source(cache, 'oc20_dense_mappings.tar.gz')) as archive:
        return tuple(Reader(archive.extractfile(f'oc20dense_{key}.pkl')).load()
                     for key in ('mapping', 'targets'))


def export(folder, name, record):
    if not re.fullmatch(r'[A-Za-z0-9_()-]+', name):
        raise ValueError(name)
    atoms = Atoms(numbers=record.arrays['numbers'], positions=record.arrays['positions'],
                  cell=record._cellobj.array, pbc=getattr(record, '_pbc', folder.name == 'crystals'))
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise ValueError(name)
    write(folder / (name + '.cif'), atoms, format='cif')


def generate(cache, root):
    bulks = Reader(source(cache, 'bulks.pkl')).load()
    ads = Reader(source(cache, 'adsorbates.pkl')).load()
    mapping, targets = tables(cache)
    crystals = {item[1]: item[0] for item in bulks}
    energies = {(system, config): value for system, rows in targets.items() for config, value in rows}
    if (len(crystals), len(ads), len(mapping), len(energies)) != (11410, 86, 85658, 65073):
        raise ValueError('Unexpected source counts')
    fields = 'system_id config_id mpid miller_idx shift top adsorbate adsorption_site'.split()
    seen = set()
    with (root / 'pairs/adsorption_data.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['pair_id', *fields, 'adsorption_energy', 'energy_found', 'dataset'])
        for sid in tqdm(range(len(mapping)), desc='Build pairs', ascii=True):
            row = mapping[sid]
            key = row['system_id'], row['config_id']
            idx = int(key[0].split('_')[0])
            if key in seen or row['mpid'] not in crystals or ads[idx][1] != row['adsorbate']:
                raise ValueError(f'Inconsistent pair {sid}: {key}')
            seen.add(key)
            writer.writerow([sid, *(row[k] for k in fields), energies.get(key), key in energies, 'OC20-Dense'])
    if energies.keys() - seen:
        raise ValueError('Unmatched targets')
    print('Pairs: 85658; matched: 65073; missing: 20585', flush=True)
    for idx, (record, label, *_) in tqdm(ads.items(), desc='Export molecules', ascii=True):
        export(root / 'molecules', f'ads_{idx:03d}_' + label.replace('*', 'star'), record)
    for name, record in tqdm(crystals.items(), desc='Export crystals', ascii=True):
        export(root / 'crystals', name, record)
    print('Crystals: 11410; molecules: 86', flush=True)


def verify(root, ref):
    path = 'pairs/adsorption_data.csv'
    with (root / path).open(newline='', encoding='utf-8') as a, (ref / path).open(newline='', encoding='utf-8-sig') as b:
        for i, (x, y) in enumerate(zip_longest(csv.reader(a), csv.reader(b))):
            if x != y:
                raise ValueError(f'CSV record {i}: {x} != {y}')
    print('CSV: all fields match', flush=True)
    for group in ('molecules', 'crystals'):
        names = {p.name for p in (root / group).glob('*.cif')}
        old = {p.name for p in (ref / group).glob('*.cif')}
        if group == 'crystals' and 'mp-12.cif' in old:
            old.remove('mp-12.cif')
            print('Reference only: mp-12.cif (not in source)')
        if names != old:
            raise ValueError(f'{group}: {sorted(names ^ old)[:10]}')
        changed = []
        for name in tqdm(sorted(names), desc=f'Verify {group}', ascii=True):
            a = (root / group / name).read_bytes().split()
            b = (ref / group / name).read_bytes().split()
            if a != b:
                changed.append(name)
        print(group, 'different CIFs:', len(changed), changed[:5], flush=True)
        if changed:
            raise ValueError('CIF comparison failed')


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value):
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def publish(root, output):
    # Check all existing results before adding any missing files.
    pending = []
    for src in tqdm(list(root.glob('*/*')), desc='Check existing files', ascii=True):
        dst = output / src.relative_to(root)
        if not dst.exists():
            pending.append((src, dst))
        elif src.read_bytes() != dst.read_bytes():
            raise FileExistsError(f'Different existing file: {dst}. Use another --output.')
    for src, dst in tqdm(pending, desc='Add missing files', ascii=True):
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open('xb') as f:
            f.write(src.read_bytes())
    print(f'Added {len(pending)} files; existing files preserved.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=f'Relative paths use project root: {PROJECT_ROOT}')
    parser.add_argument('--cache', type=project_path, default=f'{ACQUISITION}/source/oc20')
    parser.add_argument('--output', type=project_path, default=ACQUISITION)
    parser.add_argument('--reference', type=project_path, help='Optional read-only legacy data directory')
    args = parser.parse_args()
    groups = ('crystals', 'molecules', 'pairs')
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        root = Path(temp)
        for group in groups:
            (root / group).mkdir()
        generate(args.cache, root)
        if args.reference:
            verify(root, args.reference)
        publish(root, args.output)
    print('Done:', args.output.resolve())


if __name__ == '__main__':
    main()

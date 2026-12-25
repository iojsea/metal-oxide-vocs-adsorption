"""Predict all screening combinations, with no experimental or DFT labels."""
import argparse
import csv
import hashlib
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile, TemporaryDirectory
from pathlib import Path

import torch
from tqdm import tqdm
from predict import DATA, ROOT, MODEL, PREDICTIONS, SURFACES, graph_input, load_model, surface_info

OUT = PREDICTIONS
ENERGY = 'predicted_adsorption_energy_eV'


def publish(source, dest):
    dest.parent.mkdir(exist_ok=True)
    # Moving a file out of a private Windows staging directory preserves its restrictive ACL.
    with NamedTemporaryFile(dir=dest.parent, delete=False) as output:
        temp = Path(output.name)
    try:
        shutil.copyfile(source, temp)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def export(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def database(path, rows):
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute('''CREATE TABLE predictions (
                surface TEXT, oxide TEXT NOT NULL, h INTEGER, k INTEGER, l INTEGER, voc_id INTEGER,
                reference_name TEXT, reference_smiles TEXT, crystal_cif TEXT, molecule_cif TEXT,
                value_type TEXT NOT NULL CHECK(value_type='model_prediction'), model TEXT, epoch INTEGER,
                predicted_adsorption_energy_eV REAL NOT NULL, PRIMARY KEY(surface,voc_id))''')
            columns = ','.join(rows[0])
            params = ','.join(':'+key for key in rows[0])
            db.executemany(f'INSERT INTO predictions ({columns}) VALUES ({params})', rows)
            db.execute('CREATE INDEX by_voc ON predictions(voc_id)')
            if db.execute('PRAGMA integrity_check').fetchone() != ('ok',):
                raise ValueError('Database integrity check failed')
    finally:
        db.close()


@torch.inference_mode()
def main(device):
    model, epoch = load_model(device)
    files = sorted((DATA / 'vocs').glob('*.cif'), key=lambda p: int(p.stem))
    with (DATA / 'voc_reference.csv').open(encoding='utf-8-sig', newline='') as f:
        refs = list(csv.DictReader(f))
    lookup = {int(r['number']): r for r in refs}
    if len(refs) != 816 or sorted(lookup) != list(range(1, 817)) or [int(p.stem) for p in files] != sorted(lookup):
        raise ValueError('Expected exactly one CIF and reference record per VOC ID (1-816)')
    # Independent encoders in eval mode allow each CIF to be encoded just once.
    vectors = []
    for path in tqdm(files, desc='VOC graphs', ascii=True):
        try:
            vectors.append(model.molecule_net(graph_input(path, 'molecule', device), 'molecule'))
        except Exception as exc:
            raise RuntimeError(f'Cannot encode {path}') from exc
    molecules = torch.cat(vectors)
    rows, summary = [], []
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        staging = Path(temp)
        for key in tqdm(SURFACES, desc='Oxide surfaces', ascii=True):
            path, hkl = surface_info(key)
            crystal = model.crystal_net(graph_input(path, 'crystal', device), 'crystal')
            surface = torch.tensor([hkl], device=device, dtype=torch.float32)
            values = model.fusion_net(crystal.expand(len(files), -1), molecules, surface.expand(len(files), -1)).flatten()
            if not torch.isfinite(values).all():
                raise ValueError(f'Non-finite predictions for {key}')
            group = []
            for file, value in zip(files, values.tolist(), strict=True):
                number = int(file.stem)
                ref = lookup[number]
                group.append(dict(surface=key, oxide=key.rsplit('_', 1)[0], h=hkl[0], k=hkl[1], l=hkl[2],
                                  voc_id=number, reference_name=ref['name'], reference_smiles=ref['SMILES'],
                                  crystal_cif=path.relative_to(ROOT).as_posix(), molecule_cif=file.relative_to(ROOT).as_posix(),
                                  value_type='model_prediction', model='Exp07', epoch=epoch, predicted_adsorption_energy_eV=value))
            rows.extend(group)
            (staging / key).mkdir()
            export(staging / key / 'predictions.csv', group)
            summary.append(dict(surface=key, count=len(group), min_predicted_eV=values.min().item(),
                                mean_predicted_eV=values.double().mean().item(), max_predicted_eV=values.max().item()))
        export(staging / 'predictions.csv', rows)
        export(staging / 'summary.csv', summary)
        database(staging / 'predictions.sqlite', rows)
        manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), device=device, torch=str(torch.__version__),
                        checkpoint=MODEL.relative_to(ROOT).as_posix(), epoch=epoch,
                        checkpoint_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                        surfaces=list(SURFACES), voc_count=len(files), rows=len(rows), energy_column=ENERGY,
                        value_type='model_prediction', unit='eV',
                        note='Predictions only, not measured or DFT labels. Names and SMILES joined by VOC ID only.')
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        for file in list(staging.rglob('*')):
            if file.is_file():
                publish(file, OUT / file.relative_to(staging))
    print(f'{len(rows)} predictions: {OUT}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    main(parser.parse_args().device)

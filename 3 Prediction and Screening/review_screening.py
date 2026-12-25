"""Replay historical predictions by CIF ID, independently of SMILES identity."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from predict import DATA, ROOT, PREDICTIONS, RESULTS, SURFACES, AdsorptionEnergyPredictor, graph_input, surface_info

OUT = RESULTS / 'Screening Review'
IDS = list(range(1, 817))
TOL = 1e-5


def indexed(frame, key='number'):
    frame = frame.set_index(key, verify_integrity=True).sort_index()
    if frame.index.tolist() != IDS:
        raise ValueError(f'Expected IDs 1-816: {key}')
    return frame


def check_file(source, local):
    if source.read_bytes() != local.read_bytes():
        raise ValueError(f'Input differs: {local}')
    return local


@torch.inference_mode()
def main(project):
    raw = project / 'Data0118'
    ref = indexed(pd.read_excel(raw / 'data-0118.xlsx', keep_default_na=False))
    prototype = indexed(pd.read_excel(raw / 'Data_Smiles_AdsorptionEnergy.xlsx'))
    audit = indexed(pd.read_csv(ROOT / '4 Structure Activity Relationship/Results/structure_audit.csv'))
    if not ref.SMILES.str.strip().equals(prototype.SMILES.str.strip()):
        raise ValueError('Reference SMILES differ')
    checkpoint = project / 'new_data_0110 copy/transfer_learning_results/best_model.pt'
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype,
                                           np.dtypes.Float64DType, np.dtypes.Float32DType]):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['epoch'] != 191:
        raise ValueError('Unexpected historical checkpoint')
    torch.set_num_threads(1)
    model = AdsorptionEnergyPredictor(per_graph_mean=True).eval()
    model.load_state_dict(state['model_state_dict'])
    vectors = []
    for i in tqdm(IDS, desc='Verify and encode molecular CIFs', ascii=True):
        path = check_file(raw / f'VOCs+cif/VOCs+cif/{i}.cif', DATA / f'vocs/{i}.cif')
        vectors.append(model.molecule_net(graph_input(path, 'molecule', 'cpu'), 'molecule'))
    molecules = torch.cat(vectors)
    tables, summary = [], []
    for surface in SURFACES:
        path, hkl = surface_info(surface)
        check_file(raw / 'crystals' / path.name, path)
        oxide, digits = surface.rsplit('_', 1)
        book, = project.rglob(f'batch_prediction_results_{oxide}_({digits}).xlsx')
        old = indexed(pd.read_excel(book))
        current = indexed(pd.read_csv(PREDICTIONS / surface / 'predictions.csv',
                                      keep_default_na=False), 'voc_id')
        names = [f'{i}.cif' for i in IDS]
        if not (old.iloc[:, 0].tolist() == names and old.iloc[:, 3].eq(path.name).all()
                and old.iloc[:, 4].eq(str(hkl)).all() and current.surface.eq(surface).all()
                and current.molecule_cif.tolist() == [(DATA / 'vocs' / n).relative_to(ROOT).as_posix() for n in names]
                and current.crystal_cif.eq(path.relative_to(ROOT).as_posix()).all()
                and current.model.eq('Exp07').all() and current.epoch.eq(154).all()
                and current.value_type.eq('model_prediction').all()
                and current.reference_smiles.str.strip().equals(ref.SMILES.str.strip())):
            raise ValueError(f'Unexpected input mapping: {surface}')
        crystal = model.crystal_net(graph_input(path, 'crystal', 'cpu'), 'crystal')
        values = model.fusion_net(crystal.expand(len(IDS), -1), molecules,
                                  torch.tensor([hkl], dtype=torch.float32).expand(len(IDS), -1))
        target = old['\u5438\u9644\u80fd (eV)']
        if surface == 'TiO2_anatase_101' and not np.allclose(
                target, prototype['AdsorptionEnergy (eV)'], atol=1e-10, rtol=0):
            raise ValueError('Historical prototype targets differ')
        exp07 = current.predicted_adsorption_energy_eV
        replay = values.flatten().numpy().astype(float)
        if not np.isfinite([target, replay, exp07]).all():
            raise ValueError(surface)
        error = (target - replay).abs()
        delta = exp07 - target
        tables.append(pd.DataFrame(dict(surface=surface, molecule_cif=names,
            smiles_by_id=ref.SMILES.str.strip(), structure_status=audit.status,
            historical_prediction_eV=target, replay_epoch191_eV=replay, abs_error_eV=error,
            exp07_epoch154_eV=exp07, exp07_minus_historical_eV=delta)))
        summary.append(dict(surface=surface, rows=len(error), within_1e_5=int((error <= TOL).sum()),
                            max_error_eV=error.max(), mean_abs_error_eV=error.mean(),
                            exp07_mean_abs_difference_eV=delta.abs().mean()))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(OUT / 'comparison.csv', index_label='number', encoding='utf-8-sig')
    report = pd.DataFrame(summary)
    report.to_csv(OUT / 'summary.csv', index=False, encoding='utf-8-sig')
    print(report.to_string(index=False))
    if report.max_error_eV.max() > TOL:
        raise ValueError('Historical replay differs beyond tolerance; see comparison.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path, help='Historical project containing Data0118')
    main(parser.parse_args().project)

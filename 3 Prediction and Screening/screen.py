"""Rank CIFs by predicted energy within each surface and export a VOC-by-surface matrix."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


STAGE = Path(__file__).resolve().parent
SOURCE = STAGE / 'Results/Prediction'
OUT = STAGE / 'Results/Screening'
AUDIT = STAGE.parent / '4 Structure Activity Relationship/Results/structure_audit.csv'


def main():
    meta = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf-8'))
    energy = meta['energy_column']
    df = pd.read_csv(SOURCE / 'predictions.csv', keep_default_na=False, float_precision='round_trip')
    ids = pd.RangeIndex(1, meta['voc_count'] + 1, name='voc_id')
    matrix = df.pivot(index='voc_id', columns='surface', values=energy)
    if (not matrix.index.equals(ids) or set(matrix.columns) != set(meta['surfaces'])
            or not np.isfinite(matrix.to_numpy()).all() or len(df) != meta['rows']
            or not df.model.eq('Exp07').all() or not df.epoch.eq(154).all()
            or not df.value_type.eq('model_prediction').all()):
        raise ValueError('Expected one finite Exp07 epoch 154 prediction per surface and VOC ID')

    # Names and SMILES are ID-based annotations, not verified molecular identities.
    if AUDIT.is_file():
        audit = pd.read_csv(AUDIT).set_index('number', verify_integrity=True).sort_index()
        if not audit.index.equals(ids) or not audit.status.isin(['match', 'mismatch', 'unresolved']).all():
            raise ValueError('Unexpected structure audit IDs or status')
        df['structure_status'] = df.voc_id.map(audit.status)
    else:
        df['structure_status'] = 'not_checked'
    df['rank'] = df.groupby('surface')[energy].rank(method='min').astype(int)
    columns = ['surface', 'rank', 'voc_id', energy, 'structure_status', 'reference_name',
               'reference_smiles', 'molecule_cif', 'model', 'epoch']
    OUT.mkdir(parents=True, exist_ok=True)
    df.sort_values(['surface', 'rank', 'voc_id'])[columns].to_csv(
        OUT / 'ranking.csv', index=False, encoding='utf-8-sig')
    matrix[meta['surfaces']].to_csv(OUT / 'energy_matrix_eV.csv', encoding='utf-8-sig')
    print(f'{len(df)} predictions, {len(ids)} VOCs, {len(matrix.columns)} surfaces: {OUT}')


if __name__ == '__main__':
    main()

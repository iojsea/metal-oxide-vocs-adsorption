"""Exploratory ID join, not chemically validated structure labels."""
import argparse
import sys
import numpy as np
from pathlib import Path
import pandas as pd

STAGE = Path(__file__).resolve().parent
sys.path[:0] = [str(STAGE/'2 Metal Oxide GCN'), str(STAGE/'3 Traditional ML')]
from batch_train import surfaces, train, dataset
from shap_analysis import explain

FOCUS = 'TiO2_anatase_101'
OUT = STAGE/'Results/Exp07 by ID'


def graphs(device):
    reference = dataset(FOCUS, by_id=True)[0].SMILES
    scores, groups = [], []
    for key in [FOCUS] + [s for s in surfaces() if s != FOCUS]:
        if not dataset(key, by_id=True)[0].SMILES.equals(reference):
            raise ValueError(key)
        scores.append(train(key, device, by_id=True))
        groups.append(explain(key, device, by_id=True))
        if key == FOCUS:
            explain(key, device, by_id=True, all_rows=True)
        pd.DataFrame(scores).to_csv(OUT/'gcn_metrics.csv', index=False)
        pd.concat(groups).to_csv(OUT/'test_groups.csv', index=False)


def fingerprints():
    import pipeline
    df = dataset(FOCUS, by_id=True)[0]
    out = OUT/'fingerprints'/FOCUS
    out.mkdir(parents=True, exist_ok=True)
    book = out/'merged_adsorption_molecular_data.xlsx'
    df.rename(columns={'target_eV':pipeline.TARGET}).assign(
        source='Exp07_epoch154_by_id', surface=FOCUS).to_excel(book, index=False)
    for name in ('RF', 'XGB'):
        pipeline.tune(name, book, out, 'Exp07_epoch154_by_id')
    for kind in ('MACCS', 'Morgan'):
        pipeline.explain(kind, book, out, include_all=True)


def summarize():
    from sklearn.metrics import r2_score
    import matplotlib.pyplot as plt
    from pipeline import TARGET
    gcn = OUT/'gcn'/FOCUS
    frame = pd.read_csv(gcn/'predictions.csv').set_index('number')
    test = frame.query("split == 'test'").copy().rename(columns={'gcn_eV':'GCN'})
    np.testing.assert_array_equal(pd.read_csv(gcn/'shap_all/additivity.csv').number, frame.index)
    models = ['GCN']
    for kind in ['MACCS','Morgan']:
        for method in ['RF','XGB']:
            folder = OUT/'fingerprints'/FOCUS/kind/method
            df = pd.read_csv(folder/'test_predictions.csv').set_index('number').sort_index()
            np.testing.assert_array_equal(df.index, test.index)
            np.testing.assert_allclose(df[TARGET], test.target_eV, atol=1e-12, rtol=0)
            with np.load(folder/'shap_all.npz') as values:
                np.testing.assert_array_equal(values['number'], frame.index)
                if not np.isfinite(values['shap']).all():
                    raise ValueError(folder)
            models.append(kind+' '+method)
            test[models[-1]] = df.predicted_eV
    test.to_csv(OUT/'paired_test.csv')
    rows = []
    for status, d in [('all',test), *test.groupby('structure_status')]:
        for model in models:
            diff = d[model]-d.target_eV
            rows.append(dict(status=status, model=model, n=len(d), mae=diff.abs().mean(),
                             rmse=np.sqrt((diff**2).mean()), r2=r2_score(d.target_eV,d[model])))
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT/'model_comparison.csv', index=False)
    print(scores.to_string(index=False))
    for key in surfaces():
        pred = pd.read_csv(OUT/'gcn'/key/'predictions.csv').set_index('number')
        pd.testing.assert_frame_equal(frame[['split','SMILES']],pred[['split','SMILES']])
        checks = pd.read_csv(OUT/'gcn'/key/'shap/additivity.csv')
        np.testing.assert_array_equal(sorted(checks.number),test.index)
    groups = pd.read_csv(OUT/'test_groups.csv')
    mat = groups.pivot(index='group', columns='surface', values='mean_shap_eV')
    mat.to_csv(OUT/'group_contributions_eV.csv')
    fig, (left,right) = plt.subplots(1,2,figsize=(14,6),width_ratios=[1,1.6],layout='constrained')
    left.barh(models, scores.query("status == 'all'").rmse,color='#16796e')
    left.invert_yaxis()
    left.set(xlabel='Test RMSE (eV)',title='TiO2 anatase (101) | 163 held-out IDs')
    counts = groups.groupby('group').molecules.first()
    limit = mat.abs().max().max()
    heat = right.imshow(mat, cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
    right.set_xticks(range(len(mat.columns)),mat.columns,rotation=45,ha='right')
    right.set_yticks(range(len(mat)),[f'{g} ({counts[g]})' for g in mat.index])
    right.set_title('Mean summed atom contributions | test set')
    fig.colorbar(heat,ax=right,label='eV')
    fig.suptitle('Exp07 surrogate models | ID-based pairing, chemical identity not verified')
    fig.savefig(OUT/'comparison.png',dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', choices=['A','B','both','summary'], default='both')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.route in ('A','both'):
        graphs(args.device)
    if args.route in ('B','both'):
        fingerprints()
    if args.route in ('both','summary'):
        summarize()

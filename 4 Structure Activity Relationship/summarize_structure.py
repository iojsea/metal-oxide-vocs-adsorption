"""Validate structure-activity outputs and plot held-out structure associations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(__file__).resolve().parent / 'Results'
OX = RUNS/'Matched GCN'
ML = RUNS/'Traditional ML'


def classical():
    results = []
    test = pd.read_csv(RUNS/'SMILES Prototype/predictions.csv').query("split=='test'").set_index('number')
    fig, axes = plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for ax, path in zip(axes.flat, sorted(ML.glob('*/*/metrics.json')), strict=True):
        folder = path.parent
        metrics = json.loads(path.read_text())
        pred = pd.read_csv(folder/'test_predictions.csv')
        data = np.load(folder/'shap.npz')
        np.testing.assert_array_equal(pred.number, data['number'])
        assert set(test.index)==set(pred.number) and not set(pred.number)&set(data['background_numbers'])
        np.testing.assert_allclose(pred[metrics['target']], test.loc[pred.number,'target_eV'],atol=1e-10)
        np.testing.assert_allclose(data['shap'].sum(1)+data['base_eV'],pred.predicted_eV,atol=1e-4)
        results.append(metrics)
        top = pd.read_csv(folder/'importance.csv').head(10).iloc[::-1]
        ax.barh(top.bit.astype(str), top.mean_abs_shap_eV, color='#16776e' if metrics['model']=='RF' else '#c05838')
        ax.set(title=f"{metrics['fingerprint']} / {metrics['model']}    R2 = {metrics['r2']:.3f}",ylabel='Bit',xlabel='Mean absolute SHAP (eV)')
    fig.suptitle('Historical workbook | 163 held-out molecules')
    fig.savefig(ML/'fingerprint_importance.png',dpi=170)
    plt.close(fig)
    pd.DataFrame(results).to_csv(ML/'metrics.csv', index=False, encoding='utf-8-sig')


def surfaces():
    scores = pd.read_csv(OX/'metrics.csv')
    source = pd.read_csv(ROOT/'3 Prediction and Screening/Results/Prediction/predictions.csv').pivot(index='voc_id',columns='surface',values='predicted_adsorption_energy_eV')
    audit = pd.read_csv(ROOT/'4 Structure Activity Relationship/Results/structure_audit.csv').query("status=='match'")
    assert len(scores)==11 and set(scores.surface)==set(source.columns)
    reference = None
    for row in scores.itertuples():
        folder = OX / row.surface
        df = pd.read_csv(folder/'predictions.csv').set_index('number')
        np.testing.assert_array_equal(df.index,audit.number)
        np.testing.assert_allclose(df.target_eV,source.loc[df.index,row.surface],atol=1e-9)
        if reference is None:
            reference = df.split
        assert reference.equals(df.split)
        test = df.query("split=='test'")
        np.testing.assert_allclose(r2_score(test.target_eV,test.gcn_eV),row.r2,atol=1e-5)
        checks = pd.read_csv(folder/'shap/additivity.csv')
        assert set(checks.number)==set(test.index) and checks.error_eV.max()<1e-4
    source.loc[audit.number].to_csv(OX/'matched_exp07_eV.csv')
    groups = pd.read_csv(OX/'group_summary.csv')
    counts = groups.groupby('group').molecules.min()
    table = groups.pivot(index='surface',columns='group',values='mean_shap_eV').loc[scores.surface,counts[counts>=5].index]
    fig,(a,b)=plt.subplots(1,2,figsize=(14,7),gridspec_kw={'width_ratios':[1,2]},layout='constrained')
    limit = np.max(np.abs(table.values))
    image=b.imshow(table.values,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
    b.set(xticks=np.arange(len(table.columns)),xticklabels=[f'{c}\nn={counts[c]}' for c in table.columns],yticks=[],title='Mean sum of atom contributions (eV)')
    for (i,j),value in np.ndenumerate(table.values):
        b.text(j,i,f'{value:.2f}',ha='center',va='center',color='white' if abs(value)>.6*limit else 'black')
    a.barh(scores.surface,scores.r2,color='#176f69')
    a.set_ylim(len(scores)-.5,-.5)
    a.set_title('GCN vs Exp07 | Test R2')
    fig.colorbar(image,ax=b,shrink=.75)
    fig.suptitle('Structure attribution on matched molecules | overlapping groups, not causal effects')
    fig.savefig(OX/'surface_comparison.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    classical()
    surfaces()

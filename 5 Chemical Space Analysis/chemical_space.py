"""MACCS PCA for VOCs, joint UMAP and neighbors for crystal/adsorbate pairs."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent
SAR = ROOT/'4 Structure Activity Relationship'
OUT = STAGE/'Results'
SURFACE = 'TiO2_anatase_101'
PARAMS = dict(n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42,
              init='random', n_jobs=1, n_components=2)


def molecular_pca():
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    df = pd.read_csv(SAR/'Results/Exp07 by ID/gcn'/SURFACE/'predictions.csv', keep_default_na=False)
    if df.number.tolist() != list(range(1,817)) or not df.target_source.eq('Exp07_prediction').all():
        raise ValueError('Check stage 4 Exp07 inputs')
    df = df[['number','SMILES','structure_status','target_eV']].rename(columns={'target_eV':'exp07_by_id_eV'})
    mols = [Chem.MolFromSmiles(s) for s in df.SMILES]
    x = np.array([list(MACCSkeys.GenMACCSKeys(m)) for m in mols], dtype=float)
    pca = PCA(n_components=3, svd_solver='full')
    names = ['PC1','PC2','PC3']
    df[names] = pca.fit_transform(StandardScaler().fit_transform(x))
    book = SAR/'Data/merged_adsorption_molecular_data.xlsx'
    old = pd.read_excel(book,usecols=[0,1,2]).set_index('number').loc[df.number]
    np.testing.assert_array_equal(old.SMILES.str.strip(),df.SMILES)
    df['historical_by_id_eV'] = old.iloc[:,1].to_numpy()
    df.to_csv(OUT/'pca_points.csv',index=False)
    pd.DataFrame(pca.components_.T,columns=names).rename_axis('MACCS_bit').to_csv(OUT/'pca_coefficients.csv')
    ratio = pca.explained_variance_ratio_
    print('PCA',x.shape,ratio,flush=True)
    fig, axes = plt.subplots(1,2,figsize=(12,5),layout='constrained',sharex=True,sharey=True)
    bounds = df[['historical_by_id_eV','exp07_by_id_eV']].to_numpy()
    for ax,c,title in zip(axes,bounds.T,['Historical model','Exp07']):
        sc = ax.scatter(df.PC1,df.PC2,c=c,cmap='viridis',s=19,vmin=bounds.min(),vmax=bounds.max(),alpha=.83)
        ax.set(title=title,xlabel=f'PC1 ({ratio[0]:.2%})')
    axes[0].set_ylabel(f'PC2 ({ratio[1]:.2%})')
    fig.colorbar(sc,ax=axes,label='Predicted energy by ID (eV)')
    fig.suptitle('TiO2 anatase (101) | MACCS PCA | 816 records, CIF identities not verified')
    fig.savefig(OUT/'pca.png',dpi=200)
    plt.close(fig)
    (OUT/'pca.json').write_text(json.dumps(dict(rows=len(df),unique_smiles=len({Chem.MolToSmiles(m) for m in mols}),
        unique_fingerprints=len(np.unique(x,axis=0)),explained_variance_ratio=ratio.tolist()),indent=2))


@lru_cache(None)
def pool(path):
    import torch
    g = torch.load(path,map_location='cpu',weights_only=True)
    atom = np.asarray(g['atom_fea'],dtype=np.float32)
    edge = np.asarray(g['nbr_fea'],dtype=np.float32).reshape(-1,41)
    parts = [op(a,axis=0) for a in (atom,edge) for op in (np.mean,np.std,np.max)]
    return np.concatenate([*parts,np.array([g['num_atoms'],len(atom),len(edge)],dtype=np.float32)])


def pairs():
    raw = pd.read_csv(ROOT/'0 Data/1 Raw Data/OC20 Dense/pairs/adsorption_data.csv')
    graphs = ROOT/'0 Data/4 Processed Data/OC20 Dense'
    mapping = {p.stem.split('_',2)[2].replace('star','*'):p.stem for p in (graphs/'molecule_graphs').glob('*.pt')}
    for r in raw.itertuples():
        hkl = tuple(map(int,r.miller_idx.strip('()').split(',')))
        yield graphs,r.dataset,r.pair_id,r.mpid,mapping[r.adsorbate],*hkl,r.shift,int(r.top),r.adsorption_energy if r.energy_found else None
    for label,folder in [('Alloy+VOCs','alloy_vocs'),('ads0929','ads0929')]:
        base = ROOT/'2 Transfer Learning/Data/Processed'/folder
        for r in json.loads((base/'index/adsorption_data.json').read_text(encoding='utf-8-sig')):
            yield (base,label,r['pair_id'],Path(r['crystal_cif']).stem,Path(r['molecule_cif']).stem,
                   *r['miller_indices'],None,None,r['adsorption_energy'])


def pair_features():
    rows = list(pairs())
    matrix = np.empty((len(rows),809),dtype=np.float32)
    for i,(base,_,_,crystal,molecule,h,k,l,shift,top,_) in enumerate(rows):
        matrix[i,:402] = pool(base/'crystal_graphs'/f'{crystal}.pt')
        matrix[i,402:804] = pool(base/'molecule_graphs'/f'{molecule}.pt')
        # Transfer sets have no slab shift/top metadata. Zero-fill for projection only.
        matrix[i,804:] = [h,k,l,shift or 0,top or 0]
    df = pd.DataFrame([r[1:] for r in rows],columns='dataset pair_id crystal molecule h k l shift top energy_eV'.split())
    counts = df.dataset.value_counts().to_dict()
    print(counts,matrix.shape,flush=True)
    if counts != {'OC20-Dense':85658,'Alloy+VOCs':120,'ads0929':72} or not np.isfinite(matrix).all():
        raise ValueError('Check source graphs and dataset counts')
    return df, StandardScaler(copy=False).fit_transform(matrix)


def neighbors():
    from scipy.spatial.distance import cdist
    df, matrix = pair_features()
    labels = df.dataset.to_numpy()
    query = np.flatnonzero(labels != 'OC20-Dense')
    rows = []
    for batch in np.array_split(query, 12):
        distances = cdist(matrix[batch], matrix)
        distances[np.arange(len(batch)),batch] = np.inf
        for i,d in zip(batch, distances):
            # Fractional membership prevents file order from breaking ties at rank 15.
            threshold = np.partition(d,14)[14]
            closer, tied = d < threshold, d == threshold
            weights = closer + tied * ((15-closer.sum())/tied.sum())
            record = dict(dataset=labels[i],pair_id=df.pair_id.iloc[i],ties_at_15=int(tied.sum()))
            for label in df.dataset.unique():
                mask = labels == label
                record[label+'_share'] = weights[mask].sum()/15
                record[label+'_nearest'] = d[mask].min()
            rows.append(record)
    table = pd.DataFrame(rows)
    shares = table.filter(like='_share')
    np.testing.assert_allclose(shares.sum(axis=1),1)
    table.to_csv(OUT/'neighbors.csv',index=False)
    summary = shares.groupby(table.dataset).mean()
    summary.to_csv(OUT/'neighbor_shares.csv')
    print(summary)


def joint_umap():
    os.environ.setdefault('NUMBA_CACHE_DIR', str(STAGE/'__pycache__'/'numba'))
    import umap
    df, matrix = pair_features()
    counts = df.dataset.value_counts().to_dict()
    pca = PCA(n_components=50,random_state=42)
    reduced = pca.fit_transform(matrix)
    print('PCA50 variance:',pca.explained_variance_ratio_.sum(),flush=True)
    del matrix
    coords = umap.UMAP(**PARAMS).fit_transform(reduced)
    if not np.isfinite(coords).all():
        raise ValueError('Invalid embedding')
    df[['UMAP1','UMAP2']] = coords
    df.to_csv(OUT/'umap_points.csv',index=False)
    (OUT/'umap.json').write_text(json.dumps(dict(counts=counts,params=PARAMS,dimensions=809,
        pca50_variance=float(pca.explained_variance_ratio_.sum()),missing_energy=int(df.energy_eV.isna().sum()),
        energy_in_features=False,umap_version=umap.__version__),indent=2))
    fig, ax = plt.subplots(figsize=(10,7),layout='constrained')
    for (name,d),color,size,marker in zip(df.groupby('dataset',sort=False),['#8293a0','#b64017','#007768'],[3,33,42],['.','o','^']):
        ax.scatter(d.UMAP1,d.UMAP2,s=size,marker=marker,color=color,alpha=.48 if size==3 else .85,
                   label=f'{name}  ({len(d):,})',linewidths=0,rasterized=True)
    ax.legend(frameon=False,loc='best',markerscale=1.4)
    ax.set(title='Crystal and adsorbate pairs | joint UMAP',xlabel='UMAP 1',ylabel='UMAP 2')
    fig.savefig(OUT/'umap.png',dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--method',choices=['pca','umap','neighbors','both','all'],default='all')
    method = parser.parse_args().method
    OUT.mkdir(parents=True,exist_ok=True)
    if method in ('neighbors','all'):
        neighbors()
    if method in ('pca','both','all'):
        molecular_pca()
    if method in ('umap','both','all'):
        joint_umap()
